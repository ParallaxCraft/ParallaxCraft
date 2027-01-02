//! The oriented block: the layer 1 schema of the orientation product of C3
//! (plans/fv/sparse.md §5 "What later stages can use" and Provides; plans/fv/platform.md §3.4).
//!
//! The product `orientation` has these payloads, each a container that holds canonical JSON:
//!
//! | Role | Kind | Content |
//! | --- | --- | --- |
//! | `component:<local id>` | [`COMPONENT_KIND`] | one published converged component ([`Component`]) |
//! | `review` | [`REVIEW_KIND`] | the review records of the whole orientation ([`Review`]) |
//!
//! A reference from another artifact names a component by the pair of the component payload
//! hash and its local id, never by the local id alone. Every component is in its own internal
//! frame with the frame status "scale not known". The published poses, calibrations, valid
//! regions, observations, and quality numbers all come from one checked solve.

use parallaxcraft_types::sensor::{
    CameraModelKind, EffectiveTermState, FrameTerm, FrameTermStates, FrameTerms,
};
use parallaxcraft_types::{ContentHash, ContentRef, FrameStatus, ImageId, LocalId, Pose, SensorId};
use serde::{Deserialize, Serialize};

/// The product name.
pub const PRODUCT: &str = "orientation";
/// The product version.
pub const PRODUCT_VERSION: u32 = 2;
/// The container kind of one component.
pub const COMPONENT_KIND: &str = "orientation.component";
/// The role prefix of the component payloads: `component:<local id>`.
pub const COMPONENT_ROLE: &str = "component:";
/// The container kind of the review records.
pub const REVIEW_KIND: &str = "orientation.review";
/// The role of the review payload.
pub const REVIEW_ROLE: &str = "review";

/// One published converged component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    /// The local id of the component (and of its internal frame) in this product.
    pub id: LocalId,
    /// Always [`FrameStatus::ScaleNotKnown`]: the internal frame of the reconstruction.
    pub frame: FrameStatus,
    /// The gauge of the internal frame: the reference camera (at the origin with the identity
    /// rotation when the frame was made) and the camera whose distance to it fixes the scale.
    pub reference: ImageId,
    pub scale_image: Option<ImageId>,
    /// The observation set settled within the round limit of the end sequence; when not, the
    /// product is partial with the limit `observation_set_not_settled`.
    pub settled: bool,
    /// The oriented cameras, by image id.
    pub cameras: Vec<Camera>,
    /// The calibrations of the sensors of these cameras, by sensor id.
    pub calibrations: Vec<Calibration>,
    /// The accepted tie points, by track id.
    pub points: Vec<TiePoint>,
    /// A component that a continued orientation kept from its base (C3 `start` = `continue`,
    /// `base` = `keep`; plans/fv/sparse.md §5.5 "Continuing an orientation").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continued: Option<ContinuedComponent>,
}

/// What a component of a continued orientation under `base` = `keep` holds of its base: its
/// frame is the base component's (the frame change is the identity), the kept cameras and
/// calibrations and the kept points are the base's records bit for bit, and the rest was solved
/// in scope with them held ("converged on a kept base").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuedComponent {
    /// The component of the base product.
    pub base_component: LocalId,
    /// The frame reference pair of the internal frame (plans/fv/platform.md §3.4: the payload
    /// hash of the reconstruction that defines the frame and its local id): the base
    /// component's, which is its own base's along a chain of continuations. A reference to this
    /// component's frame names this pair, so geometry made in the base's frame (a depth map of a
    /// kept image) agrees with it.
    pub frame: ContentRef,
    /// The kept cameras, by image id.
    pub kept_cameras: Vec<ImageId>,
    /// The kept points (base records under this run's track ids).
    pub kept_points: u64,
    /// The kept cameras that disagree with the added images (the kept-base check: of their
    /// base support observations on changed tracks, more than the stated share no longer pass
    /// the final checks): image, observations checked, observations that fail.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disagreeing: Vec<(ImageId, u32, u32)>,
    /// The scoped solve with this run's images did not publish: its reason (the component is
    /// its kept part, its changed tracks triangulated from the kept cameras).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scoped_failure: Option<String>,
}

/// An oriented camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub image: ImageId,
    /// The pinned content hash of the physical image.
    pub content: ContentHash,
    pub sensor: SensorId,
    /// The stored grid, pixels.
    pub width: u32,
    pub height: u32,
    /// Scene to camera, in the internal frame of the component (plans/plan.md §3.8).
    pub pose: Pose,
    /// The image's own principal point (C3 step setting `principal_point` = `photo`): pixels
    /// added to the cx, cy of its sensor's calibration ([`Camera::terms`]). Zero, and absent,
    /// when the image has the sensor's principal point.
    #[serde(default, skip_serializing_if = "is_zero_offset")]
    pub principal: [f64; 2],
    /// The image's own focal length (C3 step setting `focal_length` = `photo`): pixels added to
    /// the f of its sensor's calibration ([`Camera::terms`]). Zero, and absent, when the image
    /// has the sensor's focal length.
    #[serde(default, skip_serializing_if = "is_zero_focal")]
    pub focal: f64,
    /// The feature set that the observations of its tie points name (the matches product's
    /// feature set of the image): a continued orientation keeps the camera only with the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<ContentHash>,
}

fn is_zero_offset(d: &[f64; 2]) -> bool {
    *d == [0.0, 0.0]
}

fn is_zero_focal(d: &f64) -> bool {
    *d == 0.0
}

impl Camera {
    /// The terms of this image: its sensor's calibration terms with its own principal point and
    /// focal length.
    pub fn terms(&self, sensor: &FrameTerms) -> FrameTerms {
        FrameTerms {
            f: sensor.f + self.focal,
            cx: sensor.cx + self.principal[0],
            cy: sensor.cy + self.principal[1],
            ..*sensor
        }
    }

    /// Whether the image has calibration terms of its own (a principal point or a focal length
    /// other than its sensor's).
    pub fn has_own_terms(&self) -> bool {
        self.principal != [0.0, 0.0] || self.focal != 0.0
    }
}

/// The published calibration of a sensor: the frame model terms (exact projection equations
/// of `parallaxcraft-camera`) and the valid region computed from them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub sensor: SensorId,
    /// The camera model of the terms (absent when frame).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,

    pub width: u32,
    pub height: u32,
    pub terms: FrameTerms,
    /// The radius of the valid region about the principal point, pixels.
    pub valid_radius: f64,
    /// Whether the valid region covers the whole image.
    pub covers_image: bool,
}

/// An accepted tie point with its review values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TiePoint {
    /// The track id of the matches product.
    pub track: u32,
    /// The point in the internal frame.
    pub x: [f64; 3],
    /// The images whose observation passes the final checks: the support set that later
    /// stages use.
    pub support: Vec<ImageId>,
    /// The images whose observation the last solve used (differs from `support` only when
    /// the observation set is not settled); empty for a point triangulated after an adjustment
    /// with fewer tie points ([`TiePointReduction`]).
    pub solved: Vec<ImageId>,
    /// Over the support set: the largest reprojection error in pixels and divided by the
    /// feature scale, the triangulation angle in degrees, the mean feature scale in pixels.
    pub max_error_px: f64,
    pub max_error_normalised: f64,
    pub angle_deg: f64,
    pub mean_scale: f64,
    /// The uncertainty ratio over the support set (plans/fv/dense.md §5.15 "per tie point"):
    /// the square root of the largest over the smallest eigenvalue of the point's normal
    /// matrix with the cameras held fixed; `None` where it is not available.
    pub uncertainty_ratio: Option<f64>,
    /// The ratio is the cap (the normal matrix is singular, or the ratio above the cap).
    pub uncertainty_capped: bool,
    /// The location id of each support observation in its image's feature set, in `support`
    /// order: with the image (and the camera's feature set) the identity of the observation,
    /// which outlives the track id (plans/fv/sparse.md §5.5 "Observation identity").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locations: Vec<u32>,
    /// The other observations of the track, by image: rejected (in a camera of the component)
    /// or in an image that the component does not orient.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<TrackObservation>,
    /// The support images whose observation the orientation added to the track, with its pixel
    /// (stored grid, the centre of the first pixel at (0, 0)): the matches product's track of
    /// this id does not hold it (a join of tracks, a loop match, an image with no calibration
    /// start, or the track extension of plans/fv/sparse.md §5.5).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<AddedObservation>,
}

/// An observation of a tie point's track outside its support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackObservation {
    pub image: ImageId,
    pub location: u32,
    pub state: ObservationState,
}

/// The state of an observation outside the support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationState {
    /// In a camera of the component: the checks rejected it.
    Rejected,
    /// In an image that the component does not orient.
    NotOriented,
}

/// An observation that the orientation added to a track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AddedObservation {
    pub image: ImageId,
    pub pixel: [f64; 2],
}

/// The review records of an orientation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Review {
    /// The published components.
    pub components: Vec<ComponentReview>,
    /// The adjustment groups (components that share free sensor terms), each with its solves
    /// and calibrations; a group that publishes nothing has its reason.
    pub groups: Vec<GroupReview>,
    /// The eligible images that are not oriented, by image id, each with its reason.
    pub not_oriented: Vec<NotOriented>,
    /// The parameters of the run, by name (the versioned defaults or the step's values).
    pub parameters: Vec<(String, String)>,
    /// The link decision after the reconstruction, when there was something to decide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub links: Option<LinkReview>,
    /// The base of a continued orientation (C3 `start` = `continue`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<ContinuationReview>,
    /// The partition into sub-models and their merge, when a component was cut or the review mode
    /// was on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<PartitionReview>,
    /// The track extension with known poses (plans/fv/sparse.md §5.5), when it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extension: Option<ExtensionReview>,
    /// The verification again after a calibration change (plans/fv/sparse.md §5.5), when a
    /// sensor's calibration changed past the stated amount.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_again: Option<VerifyAgainReview>,
}

/// What the verification again after a calibration change did (plans/fv/sparse.md §5.5), over
/// the groups: the sensors whose adjusted calibration moved a projected image position past the
/// stated amount, the ordinary links of their images verified again with it, and how the matches
/// it added (no inliers before) joined the tracks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifyAgainReview {
    pub sensors: Vec<SensorChangeReview>,
    /// Links verified again; of them, verified (the others give no support), with their inliers
    /// before (of the same links) and after.
    pub pairs: u64,
    pub verified: u64,
    pub inliers_before: u64,
    pub inliers_after: u64,
    /// Inliers that were none before, and of them left out on a pixel of the mask for tie points.
    pub new_matches: u64,
    pub masked: u64,
    /// Of the new matches: both ends in one track already; observations added to tracks, and the
    /// tracks they extend; new tracks and their observations; new tracks left out by the
    /// tie-point limit; matches that join nothing (two tracks met, a location claimed twice).
    pub in_track: u64,
    pub extended: u64,
    pub tracks_extended: u64,
    pub new_tracks: u64,
    pub new_observations: u64,
    pub over_limit: u64,
    pub conflicts: u64,
    /// Groups whose end sequence ran again on the joins, and of them those whose new result was
    /// kept (it orients no fewer images).
    pub adjusted: u32,
    pub kept: u32,
}

/// The change of one sensor's calibration from its start to the adjustment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorChangeReview {
    pub sensor: SensorId,
    /// The largest move of a projected image position over the places that both calibrations
    /// cover, pixels.
    pub moved_px: f64,
    /// Places of the measured grid that the adjusted calibration covers and the start did not.
    pub gained: u32,
    /// Places of the measured grid whose start ray the adjusted calibration does not project
    /// into the image.
    pub lost: u32,
    /// Past the stated amount: its links were verified again.
    pub changed: bool,
}

/// The continuation record of an orientation (plans/fv/sparse.md §5.5 "Continuing an
/// orientation"): its base, the kept images and the targets, the tracks kept and changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuationReview {
    /// The base: the orientation product (its header) that the run continued.
    pub base: ContentHash,
    /// `keep` or `adjust` (the C3 step setting `base`).
    pub mode: String,
    /// The kept images: base cameras whose image, feature set and sensor are unchanged.
    pub kept: Vec<ImageId>,
    /// The images that the run orients, each with why: `added`, `not_oriented_in_base`, or the
    /// reason a base camera was not kept.
    pub targets: Vec<(ImageId, String)>,
    /// Images that the base left not oriented and whose pose inputs did not change: not tried
    /// again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_tried: Vec<ImageId>,
    /// The tracks of this run that keep a base point, and those triangulated again.
    pub kept_tracks: u64,
    pub changed_tracks: u64,
    /// Images whose pose passed in two or more base components: the base components that they
    /// link (under `keep` they stay apart).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<(ImageId, Vec<LocalId>)>,
    /// Under `adjust`: the base cameras that this run no longer orients.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub no_longer_oriented: Vec<ImageId>,
    /// The parameters of the base run, where they differ from this run's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_parameters: Vec<(String, String)>,
}

/// The partition of an orientation into overlapping sub-models and their merge (plans/fv/
/// sparse.md §5.5 "Partition and merge", "Overlap of sub-models", "Merge with care", "Sub-model
/// review mode (R1)").
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartitionReview {
    /// The merged model was adjusted globally; `false`: the review mode, each sub-model apart.
    pub globally_adjusted: bool,
    pub submodels: Vec<SubModelReview>,
    pub borders: Vec<BorderReview>,
    /// The decisions between parts of different sub-models.
    pub decisions: Vec<MergeDecisionReview>,
    /// Joint solves of the transforms of a set with a cycle, and decisions that they rejected.
    pub joint_solves: u32,
    pub joint_rejected: u32,
    /// Parts after the merge.
    pub parts_out: u32,
    /// Copies whose pose another copy of the same merged part replaced, and copies removed
    /// with their observations (the image kept in another part).
    pub copies_replaced: u32,
    pub copies_removed: u32,
    /// The images that no sub-model posed, or that the end sequence removed, and that got their
    /// pose from the merged model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub posed_after: Vec<ImageId>,
}

/// One sub-model: its own images and its copies of images of other sub-models.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubModelReview {
    pub component: u32,
    pub images: Vec<ImageId>,
    pub copies: Vec<ImageId>,
}

/// A planned border between two sub-models (their numbers in [`PartitionReview::submodels`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BorderReview {
    pub submodels: [u32; 2],
    /// Verified pairs across the cut, shared cameras and estimated shared tracks planned.
    pub pairs: u32,
    pub cameras: u32,
    pub tracks: u32,
    /// Too little across the cut for a checked merge: no copies; the sub-models stay apart
    /// unless their reconstructions meet anyway.
    pub weak: bool,
    /// The border of a sub-model with the base of a continued orientation (its kept images, not
    /// cut again): both numbers are the sub-model's, and its copies are kept images; one that is
    /// weak leaves the sub-model to grow apart and be merged by its transform.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub base: bool,
}

/// One merge decision between two parts of different sub-models.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MergeDecisionReview {
    pub submodels: [u32; 2],
    /// Shared cameras and shared points used.
    pub cameras: u32,
    pub points: u32,
    /// `accepted`, `rejected`, `unresolved`.
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The scale of the fit, and its inliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    pub inliers: u32,
    /// Held-out items checked and explained, by the pairwise fit and by the joint solution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<[u32; 2]>,
}

/// What the track extension with known poses did, counted apart from the matches: projections
/// of points into images next to their tracks, of them with a key point location in the band,
/// passing the ratio test on a free location, one-to-one, and the observations added (agreeing
/// in orientation and scale change) with the tracks they extend.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionReview {
    pub predicted: u64,
    pub in_band: u64,
    pub distinct: u64,
    pub one_to_one: u64,
    pub added: u64,
    pub tracks: u64,
}

/// The link decision of an orientation (plans/fv/sparse.md §5.5 "Provisional critical links",
/// "Merge with care", "Components"): the provisional links of the matches and the parts that
/// the reconstruction made apart (one per start), judged on the geometry built without the
/// links. Rejected and unresolved links add no connectivity.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkReview {
    pub decisions: Vec<LinkDecisionReview>,
    /// Provisional links with no decision, with why.
    pub open: Vec<OpenLink>,
    /// The parts of the reconstruction before the joins, and after.
    pub parts_in: u32,
    pub parts_out: u32,
    /// Tracks joined by accepted links, and joins refused (the two points do not explain each
    /// other's observations within the outlier limit, or the tracks share an image).
    pub tracks_joined: u32,
    pub joins_refused: u32,
    /// Stationary candidates of the matches checked on the parts, and removed: no scene point,
    /// also none at a great distance, explains their observations (sparse §5.4 "Stationary
    /// tracks"). Those that stay are tracks of the adjustment.
    #[serde(default)]
    pub stationary_candidates: u32,
    #[serde(default)]
    pub stationary_removed: u32,
    /// The images with no calibration start, tried on the parts after the joins (P4Pf from
    /// their candidate matches; sparse §5.5 "Images with no calibration start").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub no_start: Vec<NoStartReview>,
}

/// The trial of one image with no calibration start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoStartReview {
    pub image: ImageId,
    /// It joined a part.
    pub oriented: bool,
    /// The parts where its pose passed (more than one: it joins none).
    pub parts_passed: u32,
    /// Its correspondences to the points of the part that reached the most (when it joined
    /// none), and its observations that joined tracks.
    pub correspondences: u32,
    pub joined: u32,
    /// The focal length of its pose, pixels: the start of its sensor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One decision: on two parts (a join), or on a loop inside one part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkDecisionReview {
    /// The oriented images of each part it decides on: A and B (B the larger, whose frame a join
    /// keeps), or one part for a loop.
    pub part_images: Vec<u32>,
    /// The provisional links it decides; empty for a join through shared tracks alone.
    pub links: Vec<[ImageId; 2]>,
    /// Correspondences: tracks with a point in both parts, tracks of the links' matches, and
    /// those dropped (conflicting, sharing an image, or a point that is no evidence).
    pub shared: u32,
    pub matched: u32,
    pub dropped: u32,
    pub fit_set: u32,
    pub check_set: u32,
    /// `accepted`, `rejected`, or `unresolved`.
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The fitted similarity `x_B = s Q x_A + τ`: s, the angle of Q in degrees, the RMS move of
    /// the correspondences over the length of B (a loop's drift), the RMS whitened residual, the
    /// rank test value, the inliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<LinkFit>,
    /// Held-out correspondences checked and explained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<[u32; 2]>,
}

/// The fit of a link decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkFit {
    pub scale: f64,
    pub rotation_deg: f64,
    pub move_share: f64,
    pub rms: f64,
    pub condition: f64,
    pub inliers: u32,
}

/// A provisional link with no decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenLink {
    pub link: [ImageId; 2],
    pub reason: String,
}

/// The review numbers of one published component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentReview {
    pub id: LocalId,
    pub group: u32,
    /// How the reconstruction started.
    pub start: Option<StartRecord>,
    /// Over the support set.
    pub residuals: Residuals,
    pub cameras: Vec<CameraReview>,
    /// The smallest eigenvalue ratio of the rank check of the undamped gauge-fixed system (for
    /// the matrix-free check: its lower bound, with the probability of `rank_method`).
    pub rank_ratio: f64,
    /// How the rank check decided (plans/fv/sparse.md §5.6 "The large problem": recorded, and
    /// never a certificate when probabilistic): `factorisation`, or `random_lanczos` with its
    /// bound of the probability of a missed null direction, its steps and its seed.
    pub rank_method: String,
    pub tie_points: u64,
    /// The datum and label of the camera covariances (each camera's matrix is in its
    /// [`CameraReview`]); `Err` with the reason when they are not available.
    pub covariance: Result<CovarianceRecord, String>,
}

/// The datum and the label of the camera covariances of a component (plans/fv/sparse.md §5.6
/// "Quality numbers"): conditional on the fixed and held terms and on the active observations
/// of the last solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CovarianceRecord {
    /// `inner_minimum_trace` (minimum trace over the camera centres, by an S-transformation
    /// from the gauge of the solve) or `fixed_camera` (the gauge of the solve).
    pub datum: String,
    /// The fixed-camera datum: the reference camera, the scale camera, and why the inner datum
    /// is not used (camera centres on one line do not fix the rotation about it).
    pub reference: Option<ImageId>,
    pub scale_image: Option<ImageId>,
    pub reason: Option<String>,
    /// The eigenvalue ratio of the datum matrix of the camera centres.
    pub datum_ratio: f64,
    /// Scaled by σ0² of the last solve, or unscaled (σ0 not available).
    pub scaled: bool,
}

/// The start of a reconstruction: the pair, the third camera of the block test, and why
/// better-ranked pairs were refused.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartRecord {
    pub a: ImageId,
    pub b: ImageId,
    pub third: Option<ImageId>,
    /// No candidate met the preferred targets; the best one that met the hard criteria was
    /// used.
    pub weak: bool,
    pub points: u64,
    pub median_angle_deg: f64,
    pub refused: Vec<String>,
}

/// The review numbers of one camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraReview {
    pub image: ImageId,
    pub tie_points: u64,
    pub residuals: Residuals,
    /// The 6 × 6 covariance of the pose increment, row-major: the rotation (left increment
    /// about the camera axes, radians), then the centre (scene frame, units of the
    /// component), in the datum of [`ComponentReview::covariance`]; empty when not available.
    pub pose_covariance: Vec<f64>,
    /// The record of a kept camera of a continued orientation under `keep`: the base's, as the
    /// camera is not adjusted (outside the solve scope).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub from_base: bool,
}

/// Reprojection numbers of an observation set: pixels with the full camera model, not
/// weighted, and divided by the feature scale.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Residuals {
    pub count: u64,
    pub rms_px: f64,
    pub mean_px: f64,
    pub p50_px: f64,
    pub p90_px: f64,
    pub p95_px: f64,
    pub max_px: f64,
    pub rms_normalised: f64,
    pub max_normalised: f64,
    pub p50_normalised: f64,
    pub p90_normalised: f64,
    pub p95_normalised: f64,
}

/// One adjustment group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupReview {
    /// The published components of the group.
    pub components: Vec<LocalId>,
    /// The images of the group (published or not).
    pub images: Vec<ImageId>,
    /// `None` when the group published; else the reason (its images are not oriented).
    pub failure: Option<String>,
    pub solves: Vec<SolveRecord>,
    pub calibrations: Vec<CalibrationReview>,
    /// When the group's adjustment did not fit the node's memory with the whole tie-point set:
    /// the lower limit it used and what it did (plans/fv/sparse.md §5.6 "Fewer tie points for
    /// the large problem").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tie_points: Option<TiePointReduction>,
}

/// An adjustment with fewer tie points (plans/fv/sparse.md §5.6 "Fewer tie points for the large
/// problem"): the tie-point limit of the match stage's rule that it used (a minimum per image,
/// whole tracks; partition borders and tracks across sensors kept), the tracks it adjusted, and
/// the others, triangulated after it with the cameras and the calibration held (their tie
/// points have no solved image).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TiePointReduction {
    pub limit: u32,
    /// The method of the reduced camera system of its solves (`factored`, `matrix_free`).
    pub method: String,
    /// The points and observations of the adjustment, and of the group's whole tie-point set.
    pub adjusted_points: u64,
    pub adjusted_observations: u64,
    pub all_points: u64,
    pub all_observations: u64,
    /// The tracks left out of the adjustment, and the tie points and support observations that
    /// their triangulation after it published.
    pub deferred_tracks: u64,
    pub triangulated_points: u64,
    pub triangulated_observations: u64,
    /// The memory estimates of the adjustment, bytes: with the whole set (the smaller of the two
    /// methods), and with the fewer tie points as it ran.
    pub memory_whole: u64,
    pub memory_reduced: u64,
}

/// The record of one solve of the end sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveRecord {
    pub round: u32,
    /// `converged`, `stalled`, `singular`, or `maximum_length`.
    pub stop: String,
    pub iterations: u64,
    pub accepted: u64,
    pub start_cost: f64,
    pub final_cost: f64,
    /// σ0² over the solved set (weights from the feature scale), when there is redundancy.
    pub sigma0_squared: Option<f64>,
    pub degrees_of_freedom: i64,
    /// σ0² is approximate: robust weights, or observations rejected before this solve.
    pub sigma0_approximate: bool,
    /// The loss of the solve (`least_squares`, `huber`, `cauchy`) and its scale c (whitened
    /// units; `None` for least squares).
    pub loss: String,
    pub loss_scale: Option<f64>,
    /// Per factor kind: the kind, its count, and its mean squared whitened residual per
    /// coordinate (approximate: the redundancy is not split by kind).
    pub kinds: Vec<(String, u64, f64)>,
    /// Rejections of the round of this solve: by the filter before it, and by the check after
    /// it, per limit (normalised, image-size cap; one above both counts in both).
    pub rejected_before: u64,
    pub rejected_normalised: u64,
    pub rejected_cap: u64,
    /// How the reduced camera system was solved (`factored` or `matrix_free`: plans/fv/
    /// sparse.md §5.6 "The large problem"), with the inner solves of `matrix_free`: their
    /// count, their iterations, those that ended at the iteration limit or stagnated, and
    /// those that failed (zero for `factored`).
    pub reduced: String,
    pub inner_solves: u64,
    pub inner_iterations: u64,
    pub inner_limited: u64,
    pub inner_failed: u64,
    /// The segments of the adjustment chain that ended inside this solve (plans/fv/jobs.md §4.3:
    /// a segment ends after a fixed number of attempted steps; pxc-zxvj); omitted when none did.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub cuts: u64,
}

fn is_zero_count(n: &u64) -> bool {
    *n == 0
}

/// The calibration review of a sensor of a group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationReview {
    pub sensor: SensorId,
    pub terms: FrameTerms,
    /// The saved state of each term, and its state in the final solve with the reason of
    /// each term that was not estimated.
    pub saved: FrameTermStates,
    pub effective: Vec<(FrameTerm, EffectiveTermState)>,
    /// A priori standard deviations of the estimated terms (the variance factor is apart, in
    /// the solve record) and their correlations, row-major.
    pub sigma: Vec<(FrameTerm, f64)>,
    pub correlation: Vec<f64>,
    /// The largest standard deviation of a projected image position from the estimated
    /// terms, pixels.
    pub position_sigma_px: Option<f64>,
    /// Mean residual vectors over the image (weights one over the feature scale).
    pub residual_grid: ResidualGrid,
    /// The residuals by distance from the principal point, and whether they show a radial
    /// pattern that the model does not explain (the review's warning).
    #[serde(default)]
    pub radial: RadialProfile,
    /// The frame model does not project the lens of this sensor: its positions are not to be
    /// trusted (the limit `camera_model_does_not_fit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unfit: Option<UnfitLens>,
}

/// Why the frame model of a sensor does not project its lens (the rule is
/// `parallaxcraft_sfm::evidence::unfit_lenses`'s): the rotations of its pairs, each from its own
/// points, close their triangles under the fisheye model and not under the published calibration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnfitLens {
    /// The mean closure weight of the sampled triangles (0 to 1) under the published calibration,
    /// and under the fisheye model with its best focal length.
    pub frame_closure: f64,
    pub fisheye_closure: f64,
    /// That focal length, pixels.
    pub fisheye_f: f64,
    /// The pairs compared, and the median angle between their rotations under the fisheye model
    /// and the published ones, degrees.
    pub pairs: u64,
    pub off_deg: f64,
}

/// The radial residual profile of a sensor: the support observations in rings of equal width
/// from the principal point to the farthest image corner, each with the mean radial part of the
/// residual vector (projected minus observed, outward positive, weights one over the feature
/// scale), its standard error and the RMS of the radial and of the tangential part, in pixels.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadialProfile {
    pub bins: Vec<RadialBin>,
    /// A ring shows a systematic radial residual that the model does not explain (the rule is
    /// `parallaxcraft_sfm::end::RadialProfile`'s).
    pub unexplained: bool,
}

/// One ring of a [`RadialProfile`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadialBin {
    /// The middle radius of the ring, pixels.
    pub radius_px: f64,
    pub mean_px: f64,
    pub standard_error_px: f64,
    pub rms_px: f64,
    #[serde(default)]
    pub tangential_rms_px: f64,
    pub count: u64,
}

/// The residuals over the image of one sensor, about 100 cells along width plus height.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidualGrid {
    pub columns: u32,
    pub rows: u32,
    /// Per cell, row-major: mean dx, mean dy (pixels), observation count.
    pub cells: Vec<[f64; 3]>,
}

/// An eligible image that is not oriented.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotOriented {
    pub image: ImageId,
    /// A stable code first (`no_focal_length`, `no_verified_pairs`, `no_valid_start`,
    /// `too_few_correspondences`, `ambiguous_pose`, `component_not_converged`, ...), then words.
    pub reason: String,
}
