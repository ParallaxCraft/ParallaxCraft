#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The automatic work volume of an oriented component, and the model frame that is set from it
//! (plans/fv/sparse.md §5.5 "Work volume and model frame after orientation", MVP-C4).
//!
//! Layer 2: no file or network access, no clock, no random numbers. The method is our own
//! (D7): the principal axes of the scatter of the accepted sparse points, with a sign rule
//! that never depends on the sign or the order that an eigensolver returns (D24).
//!
//! # The method
//!
//! 1. The centroid and the scatter matrix are taken over the points in the order given (a fixed
//!    order of sums), far points included: on `phone-28` the far floor is what keeps up near the
//!    normal of the floor (16° from it; without the far points the tall object turns it by 60°
//!    and more). What the box holds is decided in step 5, never here.
//! 2. The eigenvalues `l1 >= l2 >= l3` of the scatter decide where each axis comes from. Two
//!    eigenvalues are **nearly equal** when they differ by less than [`EQUAL_AXIS_SHARE`] of
//!    the largest one (never a ratio of two near-zero values); the directions of such a pair
//!    are not defined by the points. Then the axes of the reference camera are projected into
//!    that plane (or into space) in a fixed order and made orthonormal, and the report says
//!    which axes come from this rule ([`AxisSource`]).
//! 3. **X** is the axis of the largest spread, **Z** ("up") the axis of the least spread, and
//!    `Y = Z × X`, so `Q = [X Y Z]` is a proper rotation.
//! 4. **Sign of Z:** the mean camera centre is on the positive side of the point centroid, so
//!    photos taken from above give a view from above. When the cameras are on both sides (the
//!    offset along Z is below [`SIDE_TOLERANCE`] of the largest standard deviation of the
//!    points: a cave, a ring), Z takes the sign with a positive component along the first
//!    axis of [`UP_ORDER`] whose dot product is at least [`SIGN_TOLERANCE`] in absolute value.
//!    **Sign of X:** the same rule with [`X_ORDER`], starting from the +x axis of the reference
//!    camera. The report names the rule that gave each sign.
//! 5. The box is aligned to Q and holds the points that [`BoxPoints`] names, with a margin of
//!    [`MARGIN_SHARE`] of its extent on each side. [`BoxPoints::All`]: every point.
//!    [`BoxPoints::Most`]: along X and Y the range of the points without the
//!    [`TAIL_SHARE`] at each end, widened by [`RIM_SHARE`] of itself on each side and never
//!    past the last point; along Z every point inside that rectangle. A few far points then no
//!    longer stretch the box, while the block itself keeps its whole extent: the widening is more
//!    than the share left out where the photos cover it evenly (that needs 6 % of the range), where
//!    its points thin out evenly to the edge (23 %), and about what is left out where they thin out
//!    with the square of the distance to the edge, as the overlap of the photos falls off along
//!    both plan directions (43 %). Nothing that stands on the
//!    ground is cut at its top: a tall object has few points beside the ground around it, so a
//!    share of the points along Z is never left out. Each extent is at least
//!    [`FLAT_EXTENT_SHARE`] of the largest one (points on one plane or one line). With fewer
//!    than [`MIN_POINTS`] points, or points that all coincide, there is no box: [`NoBox`] says
//!    why, and it is a valid result, not an error of an item.
//! 6. The **model frame** is the absolute rotation `Qᵀ`: `X_model = Qᵀ X_internal` ([`model_frame`]).
//!    It is never a turn added to the current rotation, so a second run gives the same frame.
//!    Scale and origin of the transform are kept; the box centre is never subtracted. It is not
//!    an estimate of north.
//!
//! # Up (pxc-gx1b)
//!
//! The point of the frame is a good top view (the orthomosaic of C10 looks down its up axis).
//! [`work_volume_up`] takes up from the first source of this chain that holds, from the one that
//! the step setting `up` ([`UpRule`]) names:
//!
//! 1. **Gravity** ([`UpRule::Gravity`], the default): the cameras that stored the direction of
//!    gravity with their photos (`parallaxcraft-meta::gravity`), each turned into the scene by its
//!    camera rotation. Their mean is taken again without the directions further from it than
//!    [`GRAVITY_OUTLIER_FACTOR`] times the median angle (never less than
//!    [`GRAVITY_OUTLIER_FLOOR_DEG`]), until the set stays the same. It holds with at least
//!    [`MIN_GRAVITY_VIEWS`] directions, at least half of them kept, and a median angle to the
//!    mean of at most [`GRAVITY_SPREAD_DEG`]. Up is the opposite of the mean, with its sign:
//!    no sign rule applies. **The check** (pxc-46r5): a stored direction read with a wrong axis
//!    or sign is consistent across the photos, so the spread cannot catch it. Up from gravity is
//!    therefore compared with what steps 2 and 3 give without it. When the level cameras hold
//!    (with the ground plane, as in step 2), gravity is refused if their up lies more than
//!    [`GRAVITY_CHECK_DEG`] from it. When only a ground plane holds, gravity is refused if it
//!    points through the plane away from the cameras (within [`GRAVITY_CHECK_DEG`] of the plane's
//!    down). A plane at another angle is no witness: it may be a wall. A refused gravity is
//!    reported ([`GravityFit::refused`], with the angle to the witness), and the witness gives up.
//! 2. **Level cameras** ([`UpRule::Level`], pxc-lu0g): with no stored gravity, the cameras
//!    themselves: photographers hold a camera level about its view (no roll), however far they
//!    tilt it up or down, so the right-hand axis of each photo as it is shown (after its Exif
//!    orientation) lies across gravity, also for a photo taken straight down. Up is the direction
//!    most nearly normal to all of them: the eigenvector of the least eigenvalue of their scatter,
//!    taken again without the cameras whose roll from it is more than [`GRAVITY_OUTLIER_FACTOR`]
//!    times the median roll (never less than [`GRAVITY_OUTLIER_FLOOR_DEG`]), until the set stays
//!    the same; its sign puts the photos' down below. It holds with at least [`MIN_LEVEL_VIEWS`]
//!    cameras, at least half of them kept, a median roll of at most [`LEVEL_ROLL_DEG`], and the
//!    right-hand axes spread over a plane (the middle eigenvalue at least [`LEVEL_SPREAD`]: photos
//!    that all face one way leave the tilt about their common axis open). The mean of the photos'
//!    down directions is not used: it leans by the mean tilt of the views (18.5° on gopro-415, where
//!    this rule is 1.6° from the stored gravity and 2.5° on phone-28). When the ground plane (step 3)
//!    holds as well and lies within [`LEVEL_PLANE_AGREE_DEG`] of this up, the plane gives up: a level
//!    ground is the finer measure of the same up; one further off is a slope or a wall, and the
//!    cameras' up stays.
//! 3. **Ground plane** ([`UpRule::Plane`]): the plane that holds the most points within
//!    [`PLANE_TOLERANCE_SHARE`] of the largest standard deviation of the points, among
//!    [`PLANE_HYPOTHESES`] planes through three points drawn by a fixed-seed sampler (D24), fitted
//!    again by least squares to its points twice. It holds when it has at least
//!    [`PLANE_MIN_SHARE`] of the points. Up is its normal, with the sign rule of step 4 (cameras
//!    above, else the reference camera).
//! 4. **Points** ([`UpRule::Points`]): the axis of least spread, steps 2 to 4 above.
//!
//! With up from gravity, the cameras or a plane, **X** is the axis of the largest spread of the points across
//! up (or, when the two spreads across up are nearly equal, the reference camera's axes in that
//! plane in [`X_ORDER`]), with the sign rule of X, and `Y = Z × X`. The report ([`UpReport`])
//! says which source set up, the spread of the gravity directions, the cameras' roll, the plane's
//! share of the points, and the angle from up to the up of the points rule.
//!
//! Every number marked "Proposal" in the plan is a constant here, and a change of any of them
//! or of the method raises [`KERNEL_VERSION`] (plans/plan.md §4.3 "Cache key").
//!
//! Conventions: the camera frame has x right, y down, z forward, and a pose maps the scene to
//! the camera (`docs/conventions.md`). The image-up direction of the reference camera is −y.

use nalgebra::{Matrix3, Rotation3, SymmetricEigen, UnitQuaternion, Vector3};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_types::{Pose, Similarity};
use serde::{Deserialize, Serialize};

/// The version of the method and its checks (cache key of the task kinds).
pub const KERNEL_VERSION: u32 = 8;

/// Two scatter eigenvalues are nearly equal when they differ by less than this share of the
/// largest (Proposal: 10 %).
pub const EQUAL_AXIS_SHARE: f64 = 0.10;
/// The smallest extent of the box as a share of the largest (Proposal: 5 %).
pub const FLAT_EXTENT_SHARE: f64 = 0.05;
/// The margin of the box on each side as a share of its extent (Proposal: 2 %).
pub const MARGIN_SHARE: f64 = 0.02;
/// [`BoxPoints::Most`]: the share of the points left out at each end of X and of Y before the
/// range is widened (measured, pxc-dl14).
pub const TAIL_SHARE: f64 = 0.05;
/// [`BoxPoints::Most`]: the widening of that range on each side as a share of it (measured on
/// seven sets, pxc-clf2k: 0.25 cut 9 % of the surface of gopro-415, a wall with few points at the
/// edge of the block among it; 0.33 cuts 2 %, 0.40 cuts 0.4 %, 0.50 nothing, for 1.3 times the
/// volume of 0.40).
pub const RIM_SHARE: f64 = 0.40;
/// A sign test with a dot product of unit vectors below this value in absolute value uses the
/// next reference axis (Proposal: 0.05, about 3° from perpendicular).
pub const SIGN_TOLERANCE: f64 = 0.05;
/// The mean camera centre is on "both sides" when its offset from the centroid along up is
/// below this share of the largest standard deviation of the points (Proposal: 5 %).
pub const SIDE_TOLERANCE: f64 = 0.05;
/// The fewest points a box needs (a triangle fixes a plane).
pub const MIN_POINTS: usize = 3;
/// The fewest gravity directions that give up (Proposal).
pub const MIN_GRAVITY_VIEWS: usize = 3;
/// The largest median angle of the kept gravity directions to their mean that gives up, in
/// degrees (Proposal: 5°; measured spreads of a GoPro and a phone set are 0.6° and 0.9°, a wrong
/// axis order gives 6° and more).
pub const GRAVITY_SPREAD_DEG: f64 = 5.0;
/// The largest angle from up by gravity to up by the level cameras (or the ground plane) at
/// which gravity is kept, in degrees (crate document, "Up", the check; Proposal: the level rule
/// lies 1.0° to 2.5° from the stored gravity on phone-28, phone-42-checker and gopro-415, and holds
/// only at a median roll of [`LEVEL_ROLL_DEG`]; a wrong axis or sign of a stored vector is 90° or
/// 180° off).
pub const GRAVITY_CHECK_DEG: f64 = 10.0;
/// A gravity direction further from the mean than this many times the median angle is left out.
pub const GRAVITY_OUTLIER_FACTOR: f64 = 3.0;
/// ... but never one closer than this, in degrees.
pub const GRAVITY_OUTLIER_FLOOR_DEG: f64 = 2.0;
/// The fewest cameras that give up by the level rule (Proposal).
pub const MIN_LEVEL_VIEWS: usize = 5;
/// The largest median roll of the kept cameras that gives up by the level rule, in degrees
/// (Proposal: the cameras of gopro-415 and phone-28 roll 3.1° and 2.0° (median) from their stored
/// gravity).
pub const LEVEL_ROLL_DEG: f64 = 5.0;
/// The least middle eigenvalue of the scatter of the right-hand axes (unit vectors, mean over the
/// kept cameras) that gives up by the level rule: about 13° of spread across one axis (Proposal;
/// gopro-415 and phone-28 have 0.36 and 0.37).
pub const LEVEL_SPREAD: f64 = 0.05;
/// The ground plane gives up when it lies within this many degrees of the level rule's up
/// (Proposal: about twice the level rule's error on gopro-415 and phone-28).
pub const LEVEL_PLANE_AGREE_DEG: f64 = 5.0;
/// The planes tried by the ground-plane rule (Proposal).
pub const PLANE_HYPOTHESES: usize = 500;
/// The distance of a point from the ground plane that counts it on the plane, as a share of the
/// largest standard deviation of the points (Proposal: 1 %).
pub const PLANE_TOLERANCE_SHARE: f64 = 0.01;
/// The share of the points that the ground plane must hold (Proposal: 25 %).
pub const PLANE_MIN_SHARE: f64 = 0.25;
/// The most points that score a tried plane: an even sample of them (the fit uses them all).
const PLANE_SAMPLE: usize = 20_000;
/// The seed of the plane sampler (with the point count mixed in).
const PLANE_SEED: u64 = 0x5047_5850_4C41_4E45;

/// The tolerance of the checks of a stored box or frame (orthonormality, determinant).
const CHECK_TOLERANCE: f64 = 1e-9;

/// The points that the automatic box holds (the step setting `box_points`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxPoints {
    /// All but the few far ones (crate document, step 5).
    #[default]
    Most,
    /// Every accepted point.
    All,
}

impl BoxPoints {
    /// The word of the setting.
    pub fn word(self) -> &'static str {
        match self {
            BoxPoints::Most => "most",
            BoxPoints::All => "all",
        }
    }

    /// The value of a word of the setting.
    pub fn from_word(word: &str) -> Option<Self> {
        [BoxPoints::Most, BoxPoints::All].into_iter().find(|b| b.word() == word)
    }
}

/// The source of up that the chain starts from (the step setting `up`; crate document, "Up").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpRule {
    /// Gravity, else the level cameras, else the ground plane, else the points.
    #[default]
    Gravity,
    /// The level cameras, else the ground plane, else the points (the stored gravity is not read).
    Level,
    /// The ground plane, else the points.
    Plane,
    /// The axis of least spread of the points.
    Points,
}

impl UpRule {
    /// The word of the setting.
    pub fn word(self) -> &'static str {
        match self {
            UpRule::Gravity => "gravity",
            UpRule::Level => "level",
            UpRule::Plane => "plane",
            UpRule::Points => "points",
        }
    }

    /// The value of a word of the setting.
    pub fn from_word(word: &str) -> Option<Self> {
        [UpRule::Gravity, UpRule::Level, UpRule::Plane, UpRule::Points].into_iter().find(|b| b.word() == word)
    }
}

/// What the gravity directions of the cameras gave.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GravityFit {
    /// The cameras with a direction.
    pub views: u32,
    /// Those of them kept in the mean.
    pub used: u32,
    /// The median and the largest angle of the kept directions to their mean, in degrees.
    pub median_deg: f64,
    pub max_deg: f64,
    /// The directions met the rule (crate document, "Up", step 1).
    pub holds: bool,
    /// The angle from up by gravity to the up of the check (the level cameras, else a ground plane
    /// with the cameras above it), in degrees, when the directions held and a witness did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_check_deg: Option<f64>,
    /// The check refused up by gravity: the witness gave up.
    #[serde(default)]
    pub refused: bool,
}

/// What the level rule found (crate document, "Up", step 2).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelFit {
    /// The cameras.
    pub views: u32,
    /// Those of them kept.
    pub used: u32,
    /// The median and the largest roll of the kept cameras from up, in degrees.
    pub median_deg: f64,
    pub max_deg: f64,
    /// The middle eigenvalue of the scatter of the kept right-hand axes.
    pub spread: f64,
    /// The cameras met the rule and gave up.
    pub holds: bool,
    /// The angle from this up to the ground plane, in degrees, when both hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_plane_deg: Option<f64>,
}

/// What the ground-plane rule found.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaneFit {
    pub points: u64,
    /// The points within the tolerance of the plane.
    pub inliers: u64,
    /// The tolerance, in internal units.
    pub tolerance: f64,
    /// The plane holds enough of the points and gave up.
    pub holds: bool,
}

/// How up was found (crate document, "Up").
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpReport {
    /// The setting the chain started from.
    pub rule: UpRule,
    /// The gravity directions, when the chain looked at them and the cameras had any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravity: Option<GravityFit>,
    /// The level cameras, when the chain looked at them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<LevelFit>,
    /// The ground plane, when the chain looked for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane: Option<PlaneFit>,
    /// The angle from up to the up of the points rule, in degrees (0 when that rule set it).
    pub to_points_deg: f64,
}

/// An axis of the reference camera, as a direction in the scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceAxis {
    /// +x of the camera (image right).
    X,
    /// −y of the camera (image up).
    NegY,
    /// −z of the camera (backwards).
    NegZ,
}

/// The order of the reference axes for the sign of up (and for up from the reference camera).
pub const UP_ORDER: [ReferenceAxis; 3] = [ReferenceAxis::NegY, ReferenceAxis::NegZ, ReferenceAxis::X];
/// The order of the reference axes for the sign of the axis of the largest spread.
pub const X_ORDER: [ReferenceAxis; 3] = [ReferenceAxis::X, ReferenceAxis::NegY, ReferenceAxis::NegZ];

impl ReferenceAxis {
    /// The direction of this axis of the camera in the scene (a unit vector).
    pub fn direction(self, reference: &Pose) -> Vector3<f64> {
        let back = reference.rotation.inverse();
        match self {
            ReferenceAxis::X => back * Vector3::x(),
            ReferenceAxis::NegY => back * -Vector3::y(),
            ReferenceAxis::NegZ => back * -Vector3::z(),
        }
    }
}

/// Where an axis of the box came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisSource {
    /// The principal axis of the point scatter.
    Points,
    /// The reference camera: the scatter does not define the direction.
    ReferenceCamera,
    /// The user gave the box by numbers ([`volume_from_world`]): no axis came from a rule.
    /// The sign fields of the report then hold their first value and mean nothing.
    User,
    /// The direction of gravity that the cameras stored (up only).
    Gravity,
    /// The level cameras (up only).
    Level,
    /// The normal of the ground plane (up only).
    Plane,
}

/// The rule that gave the sign of up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "rule", content = "axis")]
pub enum UpSign {
    /// The mean camera centre is on the positive side of the point centroid.
    CamerasAbove,
    /// The cameras are on both sides: this axis of the reference camera decided.
    Reference(ReferenceAxis),
    /// Up came from gravity, which has a sign.
    Gravity,
    /// Up came from the level cameras: the photos' down is below.
    PhotosDown,
}

/// How the box axes were found. Shown with the box (plans/fv/sparse.md §5.5: "the report says
/// so").
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxisReport {
    /// The source of the axis of the largest spread.
    pub x: AxisSource,
    /// The source of up.
    pub z: AxisSource,
    /// The reference axis that gave the sign of X.
    pub x_sign: ReferenceAxis,
    /// The rule that gave the sign of up.
    pub up_sign: UpSign,
    /// For each axis (X, Y, Z): its extent was raised to the smallest share
    /// ([`FLAT_EXTENT_SHARE`]).
    pub flattened: [bool; 3],
    /// How up was found; absent for a box that the user gave.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up: Option<UpReport>,
}

/// The work volume of one component: an oriented box in the internal frame of the component.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkVolume {
    /// The centre of the box in the internal frame.
    pub centre: [f64; 3],
    /// The columns of `Q`: the unit axes X, Y, Z of the box in the internal frame.
    pub axes: [[f64; 3]; 3],
    /// Half of the extent along X, Y, Z, margin included. Finite and positive.
    pub half_extents: [f64; 3],
    pub report: AxisReport,
}

/// Why there is no box. A valid result for the component, never an error of an item.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "reason")]
pub enum NoBox {
    /// Fewer points than a box needs.
    #[error("the component has {have} points; a box needs at least {need}")]
    TooFewPoints { have: u64, need: u64 },
    /// A point, camera centre, or pose value is not a finite number.
    #[error("an input value is not finite")]
    NotFinite,
    /// The points coincide: no extent.
    #[error("all points are at one place: the box has no extent")]
    NoExtent,
}

/// A stored box or frame that is not valid.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum FrameError {
    /// A value is not finite, or an extent is not positive.
    #[error("the work volume has a value that is not finite, or an extent that is not positive")]
    NotValid,
    /// The axes are not orthonormal, or not right-handed.
    #[error("the box axes are not a proper rotation")]
    NotRotation,
}

fn vec(a: [f64; 3]) -> Vector3<f64> {
    Vector3::new(a[0], a[1], a[2])
}

fn arr(v: &Vector3<f64>) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// The first axis of `order` whose dot product with `v` has at least [`SIGN_TOLERANCE`] in
/// absolute value, with the sign that makes it positive. Some axis always qualifies for a unit
/// vector: the three reference axes are orthonormal, so one dot product is at least 1/√3.
fn sign_by_reference(v: &Vector3<f64>, order: [ReferenceAxis; 3], reference: &Pose) -> (ReferenceAxis, f64) {
    let mut best = (order[0], 1.0, -1.0_f64);
    for axis in order {
        let d = v.dot(&axis.direction(reference));
        if d.abs() >= SIGN_TOLERANCE {
            return (axis, if d < 0.0 { -1.0 } else { 1.0 });
        }
        if d.abs() > best.2 {
            best = (axis, if d < 0.0 { -1.0 } else { 1.0 }, d.abs());
        }
    }
    (best.0, best.1)
}

/// The first axis of `order` that is not (nearly) in the span of `given` (orthonormal), made
/// orthogonal to `given` and of length 1.
fn project_reference(order: [ReferenceAxis; 3], given: &[Vector3<f64>], reference: &Pose) -> Vector3<f64> {
    let mut best: Option<Vector3<f64>> = None;
    let mut best_norm = -1.0_f64;
    for axis in order {
        let mut w = axis.direction(reference);
        for g in given {
            w -= g * w.dot(g);
        }
        let norm = w.norm();
        if norm >= SIGN_TOLERANCE {
            return w / norm;
        }
        if norm > best_norm {
            best_norm = norm;
            best = Some(w);
        }
    }
    // The three axes are orthonormal and `given` has at most two vectors, so one axis has a
    // projection of at least 1/√3 and the loop has returned. This is the safe form of the end.
    match best {
        Some(w) if best_norm > 0.0 => w / best_norm,
        _ => Vector3::x(),
    }
}

/// The range of `values` without the [`TAIL_SHARE`] at each end, widened by [`RIM_SHARE`] of
/// itself on each side and never past the last value. All of them when the range has no length
/// (most values are one number), or too few values for a share to be left out.
fn range_of_most(mut values: Vec<f64>) -> (f64, f64) {
    values.sort_by(f64::total_cmp);
    let (Some(&first), Some(&last)) = (values.first(), values.last()) else { return (0.0, 0.0) };
    let cut = (TAIL_SHARE * values.len() as f64).floor() as usize;
    let (lo, hi) = (values[cut], values[values.len() - 1 - cut]);
    let rim = RIM_SHARE * (hi - lo);
    if rim > 0.0 { (first.max(lo - rim), last.min(hi + rim)) } else { (first, last) }
}

/// The automatic work volume of one component by the points rule ([`UpRule::Points`]), from its
/// accepted sparse points, its camera centres, and its reference camera (all in the internal
/// frame of the component). [`work_volume_up`] with no gravity directions.
pub fn work_volume(
    points: &[Vector3<f64>],
    camera_centres: &[Vector3<f64>],
    reference: &Pose,
    held: BoxPoints,
) -> Result<WorkVolume, NoBox> {
    work_volume_up(points, camera_centres, reference, held, UpRule::Points, &UpHints::default())
}

/// What the photos of a component say about up, in its internal frame (crate document, "Up").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UpHints {
    /// The directions of gravity (down) that cameras stored, turned into the scene.
    pub down: Vec<Vector3<f64>>,
    /// For each camera, the right-hand and the down axis of its photo as it is shown (after its
    /// Exif orientation), turned into the scene.
    pub shown: Vec<[Vector3<f64>; 2]>,
}

/// What one photo says about up, in its camera frame (x right, y down, z forward, of the stored
/// grid): the direction of gravity (down) that it stored, if any, and the right-hand and the down
/// axis of the photo as it is shown (after its Exif orientation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoUp {
    pub gravity: Option<[f64; 3]>,
    pub right: [f64; 3],
    pub down: [f64; 3],
}

/// The automatic work volume of one component, from its accepted sparse points, its camera
/// centres, its reference camera, and what its photos say about up ([`UpHints`]; all in the
/// internal frame of the component). `rule` is where the chain of up starts (crate document,
/// "Up").
///
/// Give the points, the centres, and the hints in a fixed order (by id): the sums run in that
/// order, and the result is then the same on every run (D24). The result does not depend on the
/// sign or the order of the eigenvectors of the scatter.
pub fn work_volume_up(
    points: &[Vector3<f64>],
    camera_centres: &[Vector3<f64>],
    reference: &Pose,
    held: BoxPoints,
    rule: UpRule,
    hints: &UpHints,
) -> Result<WorkVolume, NoBox> {
    let down = &hints.down;
    let finite = points
        .iter()
        .chain(camera_centres)
        .chain(down)
        .chain(hints.shown.iter().flatten())
        .all(|p| p.iter().all(|v| v.is_finite()))
        && reference.rotation.coords.iter().chain(reference.translation.iter()).all(|v| v.is_finite());
    if !finite {
        return Err(NoBox::NotFinite);
    }
    if points.len() < MIN_POINTS {
        return Err(NoBox::TooFewPoints { have: points.len() as u64, need: MIN_POINTS as u64 });
    }
    let n = points.len() as f64;
    let centroid = points.iter().fold(Vector3::zeros(), |s, p| s + p) / n;
    let scatter = points.iter().fold(Matrix3::zeros(), |s, p| {
        let d = p - centroid;
        s + d * d.transpose()
    }) / n;
    // Capped (pxc-1d0): nalgebra's uncapped eigen never returns on a non-converging matrix.
    let Some(eigen) = SymmetricEigen::try_new(scatter, f64::EPSILON, 1000) else {
        return Err(NoBox::NoExtent);
    };
    // Descending by eigenvalue. Ties are in the "nearly equal" range, where the vectors of the
    // tied eigenvalues are not used.
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));
    let (l1, l2, l3) =
        (eigen.eigenvalues[order[0]], eigen.eigenvalues[order[1]], eigen.eigenvalues[order[2]]);
    if !(l1 > 0.0 && l1.is_finite()) {
        return Err(NoBox::NoExtent);
    }
    let v = |i: usize| -> Vector3<f64> { eigen.eigenvectors.column(order[i]).into_owned().normalize() };
    let limit = EQUAL_AXIS_SHARE * l1;
    let near12 = l1 - l2 < limit;
    let near23 = l2 - l3 < limit;
    let std_max = l1.sqrt();
    let mean_camera = (!camera_centres.is_empty())
        .then(|| camera_centres.iter().fold(Vector3::zeros(), |s, c| s + c) / camera_centres.len() as f64);
    // The sign of an unsigned up through `at`: the cameras above, else the reference camera.
    let up_sign = |z_raw: &Vector3<f64>, at: &Vector3<f64>| -> (UpSign, f64) {
        let side = mean_camera.map_or(0.0, |m| (m - at).dot(z_raw));
        if side.abs() >= SIDE_TOLERANCE * std_max {
            (UpSign::CamerasAbove, if side < 0.0 { -1.0 } else { 1.0 })
        } else {
            let (axis, s) = sign_by_reference(z_raw, UP_ORDER, reference);
            (UpSign::Reference(axis), s)
        }
    };

    // The points rule: unsigned axes (X, source) and (Z, source), then their signs.
    let (x_raw, z_raw, x_src, z_src) = match (near12, near23) {
        (false, false) => {
            let (x, z) = (v(0), v(2));
            (x, z, AxisSource::Points, AxisSource::Points)
        }
        (false, true) => {
            let x = v(0);
            (x, project_reference(UP_ORDER, &[x], reference), AxisSource::Points, AxisSource::ReferenceCamera)
        }
        (true, false) => {
            let z = v(2);
            (project_reference(X_ORDER, &[z], reference), z, AxisSource::ReferenceCamera, AxisSource::Points)
        }
        (true, true) => {
            let z = project_reference(UP_ORDER, &[], reference);
            (
                project_reference(X_ORDER, &[z], reference),
                z,
                AxisSource::ReferenceCamera,
                AxisSource::ReferenceCamera,
            )
        }
    };
    let (points_sign, sz) = up_sign(&z_raw, &centroid);
    let points_up = z_raw * sz;

    // The chain of up. Up by gravity is kept only when steps 2 and 3, looked at as well, give no
    // witness against it (crate document, "Up", the check).
    let mut up = UpReport { rule, gravity: None, level: None, plane: None, to_points_deg: 0.0 };
    let mut gravity_up = None;
    if rule == UpRule::Gravity && !down.is_empty() {
        let (fit, mean) = gravity_fit(down);
        up.gravity = Some(fit);
        gravity_up = mean.filter(|_| fit.holds).map(|m| -m);
    }
    let mut level_up = None;
    if matches!(rule, UpRule::Gravity | UpRule::Level) && !hints.shown.is_empty() {
        let (fit, level) = level_fit(&hints.shown);
        up.level = Some(fit);
        level_up = level.filter(|_| fit.holds);
    }
    let mut chosen: Option<(Vector3<f64>, AxisSource, UpSign)> = None;
    if rule != UpRule::Points {
        let (fit, plane) = plane_fit(points, std_max);
        up.plane = Some(fit);
        let plane = plane.filter(|_| fit.holds);
        chosen = match (plane, level_up) {
            (Some((normal, _)), Some(level)) => {
                // The normal has no sign: the level up gives it.
                let normal = if normal.dot(&level) < 0.0 { -normal } else { normal };
                let apart = normal.angle(&level).to_degrees();
                if let Some(l) = up.level.as_mut() {
                    l.to_plane_deg = Some(apart);
                }
                if apart <= LEVEL_PLANE_AGREE_DEG {
                    Some((normal, AxisSource::Plane, UpSign::PhotosDown))
                } else {
                    Some((level, AxisSource::Level, UpSign::PhotosDown))
                }
            }
            (Some((normal, at)), None) => {
                let (sign, s) = up_sign(&normal, &at);
                Some((normal * s, AxisSource::Plane, sign))
            }
            (None, Some(level)) => Some((level, AxisSource::Level, UpSign::PhotosDown)),
            (None, None) => None,
        };
    }
    if let (Some(g), Some(fit)) = (gravity_up, up.gravity.as_mut()) {
        // The witness: the level cameras (with the plane they agree with), or a ground plane alone,
        // which speaks only against a gravity that points through it away from the cameras.
        if let Some((witness, source, sign)) = chosen {
            let apart = g.angle(&witness).to_degrees();
            fit.to_check_deg = Some(apart);
            fit.refused = match source {
                AxisSource::Plane if level_up.is_none() => {
                    sign == UpSign::CamerasAbove && apart >= 180.0 - GRAVITY_CHECK_DEG
                }
                _ => apart > GRAVITY_CHECK_DEG,
            };
        }
        if !fit.refused {
            chosen = Some((g, AxisSource::Gravity, UpSign::Gravity));
        }
    }
    let (x_raw, z, x_src, z_src, up_sign) = match chosen {
        Some((z, source, sign)) => {
            let (x, x_src) = across(&scatter, &z, limit, reference);
            up.to_points_deg = z.angle(&points_up).to_degrees();
            (x, z, x_src, source, sign)
        }
        None => (x_raw, points_up, x_src, z_src, points_sign),
    };

    // The sign of X.
    let (x_sign, sx) = sign_by_reference(&x_raw, X_ORDER, reference);
    let x = x_raw * sx;
    let y = z.cross(&x);
    let report = AxisReport { x: x_src, z: z_src, x_sign, up_sign, flattened: [false; 3], up: Some(up) };
    box_on_axes(points, centroid, [x, y, z], report, held)
}

/// The unsigned axis of the largest spread of `scatter` across the unit vector `z`: the main
/// axis of the scatter in the plane normal to `z`, or, when its two spreads there differ by less
/// than `limit`, the first reference axis of [`X_ORDER`] in that plane.
fn across(
    scatter: &Matrix3<f64>,
    z: &Vector3<f64>,
    limit: f64,
    reference: &Pose,
) -> (Vector3<f64>, AxisSource) {
    let u = project_reference(X_ORDER, &[*z], reference);
    let w = z.cross(&u);
    let (a, b, c) = (u.dot(&(scatter * u)), u.dot(&(scatter * w)), w.dot(&(scatter * w)));
    let gap = ((a - c) * (a - c) + 4.0 * b * b).sqrt();
    // A gap that is not a number gives no axis either.
    if gap.is_nan() || gap < limit {
        return (u, AxisSource::ReferenceCamera);
    }
    let theta = 0.5 * (2.0 * b).atan2(a - c);
    ((u * theta.cos() + w * theta.sin()).normalize(), AxisSource::Points)
}

/// The median of `values` (empty: 0).
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => 0.0,
        n if n % 2 == 1 => values[n / 2],
        n => 0.5 * (values[n / 2 - 1] + values[n / 2]),
    }
}

/// The robust mean of the gravity directions (crate document, "Up", step 1) and the fit; the
/// mean is `None` when the directions cancel out.
fn gravity_fit(down: &[Vector3<f64>]) -> (GravityFit, Option<Vector3<f64>>) {
    let unit: Vec<Vector3<f64>> = down.iter().filter_map(|d| d.try_normalize(f64::EPSILON)).collect();
    let mean_of = |kept: &[bool]| -> Option<Vector3<f64>> {
        unit.iter()
            .zip(kept)
            .filter(|(_, k)| **k)
            .fold(Vector3::zeros(), |s, (d, _)| s + d)
            .try_normalize(1e-12)
    };
    let angle = |d: &Vector3<f64>, m: &Vector3<f64>| d.dot(m).clamp(-1.0, 1.0).acos().to_degrees();
    let mut kept = vec![true; unit.len()];
    let mut mean = mean_of(&kept);
    for _ in 0..unit.len().max(1) {
        let Some(m) = mean else { break };
        let angles: Vec<f64> = unit.iter().map(|d| angle(d, &m)).collect();
        let limit = (GRAVITY_OUTLIER_FACTOR * median(angles.clone())).max(GRAVITY_OUTLIER_FLOOR_DEG);
        let next: Vec<bool> = angles.iter().map(|a| *a <= limit).collect();
        if next == kept {
            break;
        }
        kept = next;
        mean = mean_of(&kept);
    }
    let kept_angles: Vec<f64> = match mean {
        Some(m) => unit.iter().zip(&kept).filter(|(_, k)| **k).map(|(d, _)| angle(d, &m)).collect(),
        None => vec![],
    };
    let used = kept_angles.len();
    let max_deg = kept_angles.iter().copied().fold(0.0_f64, f64::max);
    let median_deg = median(kept_angles);
    let holds = mean.is_some()
        && used >= MIN_GRAVITY_VIEWS
        && 2 * used >= unit.len()
        && median_deg <= GRAVITY_SPREAD_DEG;
    let fit = GravityFit {
        views: down.len() as u32,
        used: used as u32,
        median_deg,
        max_deg,
        holds,
        to_check_deg: None,
        refused: false,
    };
    (fit, mean)
}

/// The level rule (crate document, "Up", step 2) on the right-hand and down axes of the photos
/// as they are shown: the fit, and up (`None` when the axes give no direction).
fn level_fit(shown: &[[Vector3<f64>; 2]]) -> (LevelFit, Option<Vector3<f64>>) {
    let axes: Vec<(Vector3<f64>, Vector3<f64>)> = shown
        .iter()
        .filter_map(|[r, d]| Some((r.try_normalize(f64::EPSILON)?, d.try_normalize(f64::EPSILON)?)))
        .collect();
    // The least and the middle eigen pair of the scatter of the kept right-hand axes, and up with
    // the sign that puts the kept photos' down below.
    let solve = |kept: &[bool]| -> Option<(Vector3<f64>, f64)> {
        let n = kept.iter().filter(|k| **k).count();
        if n == 0 {
            return None;
        }
        let (scatter, down) = axes
            .iter()
            .zip(kept)
            .filter(|(_, k)| **k)
            .fold((Matrix3::zeros(), Vector3::zeros()), |(m, s), ((r, d), _)| (m + r * r.transpose(), s + d));
        // Capped (pxc-1d0): nalgebra's uncapped eigen never returns on a non-converging matrix.
        let eigen = SymmetricEigen::try_new(scatter / n as f64, f64::EPSILON, 1000)?;
        let mut order = [0usize, 1, 2];
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let normal = eigen.eigenvectors.column(order[0]).into_owned().try_normalize(f64::EPSILON)?;
        let side = normal.dot(&down);
        (side.abs() > f64::EPSILON)
            .then(|| (if side > 0.0 { -normal } else { normal }, eigen.eigenvalues[order[1]]))
    };
    let roll = |r: &Vector3<f64>, up: &Vector3<f64>| r.dot(up).clamp(-1.0, 1.0).asin().abs().to_degrees();
    let mut kept = vec![true; axes.len()];
    let mut found = solve(&kept);
    for _ in 0..axes.len().max(1) {
        let Some((u, _)) = found else { break };
        let rolls: Vec<f64> = axes.iter().map(|(r, _)| roll(r, &u)).collect();
        let kept_rolls = rolls.iter().zip(&kept).filter(|(_, k)| **k).map(|(a, _)| *a).collect();
        let limit = (GRAVITY_OUTLIER_FACTOR * median(kept_rolls)).max(GRAVITY_OUTLIER_FLOOR_DEG);
        let next: Vec<bool> = rolls.iter().map(|a| *a <= limit).collect();
        if next == kept {
            break;
        }
        kept = next;
        found = solve(&kept);
    }
    let kept_rolls: Vec<f64> = match found {
        Some((u, _)) => axes.iter().zip(&kept).filter(|(_, k)| **k).map(|((r, _), _)| roll(r, &u)).collect(),
        None => vec![],
    };
    let used = kept_rolls.len();
    let max_deg = kept_rolls.iter().copied().fold(0.0_f64, f64::max);
    let median_deg = median(kept_rolls);
    let spread = found.map_or(0.0, |(_, s)| s);
    let holds = found.is_some()
        && used >= MIN_LEVEL_VIEWS
        && 2 * used >= axes.len()
        && median_deg <= LEVEL_ROLL_DEG
        && spread >= LEVEL_SPREAD;
    let fit = LevelFit {
        views: shown.len() as u32,
        used: used as u32,
        median_deg,
        max_deg,
        spread,
        holds,
        to_plane_deg: None,
    };
    (fit, found.map(|(u, _)| u))
}

/// A plane: its unit normal (no sign) and the centroid of its points.
type Plane = (Vector3<f64>, Vector3<f64>);

/// The ground plane of `points` (crate document, "Up", step 2): the fit, and the plane.
fn plane_fit(points: &[Vector3<f64>], std_max: f64) -> (PlaneFit, Option<Plane>) {
    let tolerance = PLANE_TOLERANCE_SHARE * std_max;
    let n = points.len();
    let mut fit = PlaneFit { points: n as u64, inliers: 0, tolerance, holds: false };
    let step = n.div_ceil(PLANE_SAMPLE).max(1);
    let sample: Vec<&Vector3<f64>> = points.iter().step_by(step).collect();
    let on = |normal: &Vector3<f64>, d: f64, p: &Vector3<f64>| (normal.dot(p) - d).abs() <= tolerance;
    let mut sampler = Sampler::new(PLANE_SEED ^ n as u64);
    let mut best: Option<(usize, Vector3<f64>, f64)> = None;
    for _ in 0..PLANE_HYPOTHESES {
        let pick = sampler.distinct(3, n);
        let [i, j, k] = pick.as_slice() else { break };
        let (a, b, c) = (points[*i], points[*j], points[*k]);
        let Some(normal) = (b - a).cross(&(c - a)).try_normalize(f64::EPSILON * std_max * std_max) else {
            continue;
        };
        let d = normal.dot(&a);
        let count = sample.iter().filter(|p| on(&normal, d, p)).count();
        if best.as_ref().is_none_or(|(c, _, _)| count > *c) {
            best = Some((count, normal, d));
        }
    }
    let Some((_, mut normal, mut d)) = best else { return (fit, None) };
    // Least squares on the plane's points, twice, then its count on all points.
    let mut at = Vector3::zeros();
    for _ in 0..2 {
        let inliers: Vec<&Vector3<f64>> = points.iter().filter(|p| on(&normal, d, p)).collect();
        if inliers.len() < MIN_POINTS {
            break;
        }
        let c = inliers.iter().fold(Vector3::zeros(), |s, p| s + *p) / inliers.len() as f64;
        let s = inliers.iter().fold(Matrix3::zeros(), |s, p| {
            let e = *p - c;
            s + e * e.transpose()
        });
        let Some(eigen) = SymmetricEigen::try_new(s, f64::EPSILON, 1000) else { break };
        let least = eigen.eigenvalues.imin();
        normal = eigen.eigenvectors.column(least).into_owned().normalize();
        d = normal.dot(&c);
        at = c;
    }
    let inliers: Vec<&Vector3<f64>> = points.iter().filter(|p| on(&normal, d, p)).collect();
    fit.inliers = inliers.len() as u64;
    if inliers.is_empty() {
        return (fit, None);
    }
    if at == Vector3::zeros() {
        at = inliers.iter().fold(Vector3::zeros(), |s, p| s + *p) / inliers.len() as f64;
    }
    fit.holds = fit.inliers as f64 >= PLANE_MIN_SHARE * n as f64 && fit.inliers >= MIN_POINTS as u64;
    (fit, Some((normal, at)))
}

/// The work volume of `points` on given axes (the columns of `Q`, a proper rotation): the box
/// of [`work_volume`] with its extents taken from the points by `held`, its axes kept (C4 `axes`
/// = `kept` on a component that a continued orientation kept from its base: plans/fv/sparse.md
/// §5.5 "Work volume and model frame"). `report` says how the axes were found.
pub fn work_volume_on_axes(
    points: &[[f64; 3]],
    axes: [[f64; 3]; 3],
    report: AxisReport,
    held: BoxPoints,
) -> Result<WorkVolume, NoBox> {
    let points: Vec<Vector3<f64>> = points.iter().map(|p| vec(*p)).collect();
    let [x, y, z] = axes.map(vec);
    if !points.iter().chain([&x, &y, &z]).all(|p| p.iter().all(|v| v.is_finite())) {
        return Err(NoBox::NotFinite);
    }
    if points.len() < MIN_POINTS {
        return Err(NoBox::TooFewPoints { have: points.len() as u64, need: MIN_POINTS as u64 });
    }
    let centroid = points.iter().fold(Vector3::zeros(), |s, p| s + p) / points.len() as f64;
    box_on_axes(&points, centroid, [x, y, z], report, held)
}

/// The box in the axes of `Q`, about the centroid: the extents of the points that `held` names
/// (in the plan axes), each raised to the smallest share and widened by the margin.
fn box_on_axes(
    points: &[Vector3<f64>],
    centroid: Vector3<f64>,
    [x, y, z]: [Vector3<f64>; 3],
    report: AxisReport,
    held: BoxPoints,
) -> Result<WorkVolume, NoBox> {
    let local: Vec<[f64; 3]> = points
        .iter()
        .map(|p| {
            let d = p - centroid;
            [d.dot(&x), d.dot(&y), d.dot(&z)]
        })
        .collect();
    let plan = match held {
        BoxPoints::All => [(f64::NEG_INFINITY, f64::INFINITY); 2],
        BoxPoints::Most => [0, 1].map(|i| range_of_most(local.iter().map(|a| a[i]).collect())),
    };
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for a in local.iter().filter(|a| (0..2).all(|i| plan[i].0 <= a[i] && a[i] <= plan[i].1)) {
        for i in 0..3 {
            lo[i] = lo[i].min(a[i]);
            hi[i] = hi[i].max(a[i]);
        }
    }
    let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let largest = extent.iter().copied().fold(0.0_f64, f64::max);
    if !(largest > 0.0 && largest.is_finite()) {
        return Err(NoBox::NoExtent);
    }
    let mut flattened = [false; 3];
    let mut half = [0.0; 3];
    let mut local_centre = Vector3::zeros();
    for i in 0..3 {
        let floor = FLAT_EXTENT_SHARE * largest;
        flattened[i] = extent[i] < floor;
        let e = extent[i].max(floor);
        half[i] = e * (0.5 + MARGIN_SHARE);
        local_centre[i] = 0.5 * (lo[i] + hi[i]);
    }
    let centre = centroid + x * local_centre[0] + y * local_centre[1] + z * local_centre[2];
    Ok(WorkVolume {
        centre: arr(&centre),
        axes: [arr(&x), arr(&y), arr(&z)],
        half_extents: half,
        report: AxisReport { flattened, ..report },
    })
}

/// The work volume of an oriented component as a stage stores it: points as arrays, one pose
/// per oriented image (scene to camera), what each photo says about up in its camera frame (in
/// the order of the poses; empty when the photos were not read), the index of the reference
/// camera, and the rule of up. The camera centres are taken from the poses in their order, and
/// each direction is turned into the scene by its pose. `None` for an index outside the poses.
pub fn oriented_work_volume(
    points: &[[f64; 3]],
    poses: &[Pose],
    photos: &[Option<PhotoUp>],
    reference: usize,
    held: BoxPoints,
    rule: UpRule,
) -> Option<Result<WorkVolume, NoBox>> {
    let reference = poses.get(reference)?;
    let points: Vec<Vector3<f64>> = points.iter().map(|p| vec(*p)).collect();
    let centres: Vec<Vector3<f64>> = poses.iter().map(Pose::centre).collect();
    let mut hints = UpHints::default();
    for (pose, photo) in poses.iter().zip(photos) {
        let Some(photo) = photo else { continue };
        let back = pose.rotation.inverse();
        if let Some(g) = photo.gravity {
            hints.down.push(back * vec(g));
        }
        hints.shown.push([back * vec(photo.right), back * vec(photo.down)]);
    }
    Some(work_volume_up(&points, &centres, reference, held, rule, &hints))
}

/// A work volume given by numbers in the world frame of a component (plans/fv/app.md §6.6 "Work
/// volume editing"), as the internal box that is stored. The world frame is `x_w = s R x_i + t`
/// (`world`): the centre is `Rᵀ(c_w − t)/s`, the axes are `Rᵀ B_w` (`B_w` from `rotation`, the
/// unit quaternion `(w, x, y, z)` of the box in the world frame), and the extents are `ℓ_w / s`;
/// the translation never enters a length and the scale never enters the rotation. The extents are the
/// full side lengths along the box axes X, Y, Z; every value must be finite, each extent
/// positive, and the quaternion of unit length (within the check tolerance).
pub fn volume_from_world(
    centre: [f64; 3],
    extents: [f64; 3],
    rotation: [f64; 4],
    world: &Similarity,
) -> Result<WorkVolume, FrameError> {
    let finite = centre.iter().chain(&extents).chain(&rotation).all(|v| v.is_finite());
    if !finite || extents.iter().any(|l| *l <= 0.0) {
        return Err(FrameError::NotValid);
    }
    let q = nalgebra::Quaternion::new(rotation[0], rotation[1], rotation[2], rotation[3]);
    if (q.norm() - 1.0).abs() > CHECK_TOLERANCE {
        return Err(FrameError::NotRotation);
    }
    let back = world.rotation().inverse();
    let s = world.scale();
    let centre = back * ((vec(centre) - world.translation()) / s);
    let b = UnitQuaternion::new_normalize(q).to_rotation_matrix().into_inner();
    let axes = Matrix3::from_columns(&[0, 1, 2].map(|k| back * b.column(k).into_owned()));
    let volume = WorkVolume {
        centre: arr(&centre),
        axes: [0, 1, 2].map(|k| arr(&axes.column(k).into_owned())),
        half_extents: extents.map(|l| l / s / 2.0),
        report: AxisReport {
            x: AxisSource::User,
            z: AxisSource::User,
            x_sign: ReferenceAxis::X,
            up_sign: UpSign::CamerasAbove,
            flattened: [false; 3],
            up: None,
        },
    };
    volume.validate()?;
    Ok(volume)
}

/// The inverse of [`volume_from_world`]: the numbers of a stored box in the world frame
/// `x_w = s R x_i + t`: the centre, the full side lengths along the box axes, and the box
/// rotation as a unit quaternion `(w, x, y, z)` in the world frame.
pub fn volume_to_world(volume: &WorkVolume, world: &Similarity) -> ([f64; 3], [f64; 3], [f64; 4]) {
    let (r, s) = (world.rotation(), world.scale());
    let centre = r * vec(volume.centre) * s + world.translation();
    let axes = Matrix3::from_columns(&[0, 1, 2].map(|k| r * vec(volume.axes[k])));
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(axes));
    let q = q.quaternion();
    (arr(&centre), volume.half_extents.map(|h| 2.0 * h * s), [q.w, q.i, q.j, q.k])
}

impl WorkVolume {
    /// `Q`: the box axes X, Y, Z as columns, in the internal frame.
    pub fn q(&self) -> Matrix3<f64> {
        Matrix3::from_columns(&[vec(self.axes[0]), vec(self.axes[1]), vec(self.axes[2])])
    }

    /// How many of `points` (internal frame) lie outside the box.
    pub fn points_outside(&self, points: &[[f64; 3]]) -> u64 {
        let (q, centre) = (self.q(), vec(self.centre));
        let inside = |p: &[f64; 3]| {
            let a = q.tr_mul(&(vec(*p) - centre));
            (0..3).all(|i| a[i].abs() <= self.half_extents[i])
        };
        points.iter().filter(|p| !inside(p)).count() as u64
    }

    /// The checks of a stored box: finite values, positive extents, and axes that are a proper
    /// rotation (orthonormal, determinant +1).
    pub fn validate(&self) -> Result<(), FrameError> {
        let finite = self.centre.iter().chain(self.axes.iter().flatten()).all(|v| v.is_finite());
        if !(finite && self.half_extents.iter().all(|h| h.is_finite() && *h > 0.0)) {
            return Err(FrameError::NotValid);
        }
        let q = self.q();
        let proper = (q.transpose() * q - Matrix3::identity()).abs().max() < CHECK_TOLERANCE
            && (q.determinant() - 1.0).abs() < CHECK_TOLERANCE;
        if proper { Ok(()) } else { Err(FrameError::NotRotation) }
    }
}

/// The model frame that a work volume gives: the absolute rotation `Qᵀ` of the block-to-world
/// transform. The scale and the origin of the transform are not part of it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelFrame {
    /// `Qᵀ` as a unit quaternion (w, x, y, z): `X_model = Qᵀ · X_internal`.
    pub rotation: [f64; 4],
    /// How the box axes were found (the report of the box).
    pub report: AxisReport,
}

/// The whole frame for a box. It sets nothing: dense processing uses it to find the admissible
/// depth of a model frame it has not been given (plans/fv/dense.md §5.14a).
pub fn model_frame(volume: &WorkVolume) -> Result<ModelFrame, FrameError> {
    volume.validate()?;
    let qt = volume.q().transpose();
    let r = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(qt));
    let q = r.quaternion();
    Ok(ModelFrame { rotation: [q.w, q.i, q.j, q.k], report: volume.report })
}

impl ModelFrame {
    /// The axes X, Y, Z of the model frame as unit vectors in the internal frame (the rows of
    /// the rotation, which takes internal to model coordinates).
    pub fn axes(&self) -> [[f64; 3]; 3] {
        let back = self.rotation().inverse();
        [0, 1, 2].map(|k| arr(&(back * Vector3::ith(k, 1.0))))
    }

    /// The rotation `Qᵀ`.
    pub fn rotation(&self) -> UnitQuaternion<f64> {
        UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
            self.rotation[0],
            self.rotation[1],
            self.rotation[2],
            self.rotation[3],
        ))
    }

    /// Whether two frames have the same rotation, within the rounding of a stored number
    /// (a text form read back can differ in the last bit; `q` and `−q` are one rotation).
    pub fn same_rotation(&self, other: &ModelFrame) -> bool {
        self.rotation().angle_to(&other.rotation()) < CHECK_TOLERANCE
    }

    /// The block-to-world transform with this rotation in place of the current one. Scale and
    /// translation stay as they are, so the origin of the internal frame stays where it is and
    /// the box centre is never subtracted. The result does not depend on the current rotation:
    /// the rotation is absolute, never a turn added to it.
    pub fn apply_to(&self, current: &Similarity) -> Result<Similarity, parallaxcraft_types::SimilarityError> {
        Similarity::new(current.scale(), self.rotation(), current.translation())
    }
}

#[cfg(test)]
mod tests;
