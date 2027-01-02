//! The stated values of the orientation kernel (plans/fv/sparse.md §5 intro: each is a
//! versioned parameter with a unit and a default). A change of any value is a change of the
//! kernel version of the stage's task kinds. Values marked Proposal are the plan's; the others
//! are this package's choices where the plan states no number (written in the close reason of
//! MVP-C3).

use parallaxcraft_ba::analysis::CheckLimits;
use parallaxcraft_ba::{ReducedMethod, SolveOptions};
use serde::{Deserialize, Serialize};

/// The stated values.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// N_min: the fewest inliers of a valid pose (Proposal 15).
    pub min_pose_inliers: usize,
    /// The inliers of a valid pose cover at least this many cells of a 4 × 4 image grid.
    pub pose_spread_cells: usize,
    /// The smallest eigenvalue ratio of the Jacobi-scaled pose normal matrix.
    pub pose_min_condition: f64,
    /// The absolute-pose threshold: this share of the mean image side, pixels.
    pub pose_threshold_share: f64,
    pub pose_max_iterations: usize,
    pub pose_confidence: f64,
    /// Hypotheses closer than these are one solution: degrees, and a share of the length of
    /// the reconstruction. Measured on phone-28 (a 37° lens): refined rivals in one minimum
    /// valley were up to 8.9° and 0.11 of the length apart (rotation and centre are coupled),
    /// the second solutions of the solver 62° and 118°; at 1° and 0.02, eleven images waited as
    /// ambiguous.
    pub distinct_rotation_deg: f64,
    pub distinct_centre_share: f64,
    /// A second pose solution within both margins of the best is an ambiguity.
    pub ambiguity_support_share: f64,
    pub ambiguity_rms_ratio: f64,
    /// A robust match of a start pair: its rays meet at more than this angle (degrees).
    pub start_robust_angle_deg: f64,
    /// Start candidates tested, in their fixed order.
    pub start_candidates: usize,
    /// Third images tried per start hypothesis.
    pub start_third_candidates: usize,
    /// Hard start criteria: points, and the median triangulation angle (degrees).
    pub start_hard_points: usize,
    pub start_hard_angle_deg: f64,
    /// Preferred start targets (Proposal 100 points).
    pub start_preferred_points: usize,
    pub start_preferred_angle_deg: f64,
    /// The smallest triangulation angle of a point (Proposal about 1.5°).
    pub point_min_angle_deg: f64,
    /// The image-size cap of a reprojection error: this share of the mean image side, pixels.
    pub reprojection_cap_share: f64,
    /// The outlier limit: k × the RMS of the normalised residuals, never below k (Proposal 3).
    pub outlier_k: f64,
    /// The end sequence's check after a solve rejects an observation that passed the check of the
    /// round before only above (1 + this) × the normalised outlier limit, and above (1 + this) ×
    /// the image-size cap (pxc-codz); one new to the solve at the limits themselves. A
    /// solve moves the observations near the limit by hundredths of their standard deviation, and
    /// at one limit for all about as many crossed it each round as the round before had rejected:
    /// fullframe-2047 rejected 4 to 17 a round from round 15 to 20 and never settled; with 0.05
    /// it settled in round 12 (pxc-k5j0).
    pub outlier_band: f64,
    /// The tie-point accuracy: the standard deviation of an image point is this × its feature
    /// scale (to be set on the development scenes so that σ0 is about 1).
    pub tie_accuracy: f64,
    /// Images that share the most points with the new ones in a local adjustment
    /// (Proposal 10).
    pub local_neighbours: usize,
    /// A global adjustment runs when the oriented count grew by this share (Proposal 10 %).
    pub global_growth_share: f64,
    /// The most steps of one solve of a growth adjustment (the end sequence's solves keep
    /// [`SolveOptions::max_iterations`]). Growth is provisional: a solve that reaches it keeps
    /// its last accepted values, and the next adjustment goes on from there. 50: on
    /// fullframe-2047 the calibration release at 1,552 images crept from step 50 to the limit of
    /// 200 for 2e-5 of its cost (2,934,246 to 2,934,191, from 3,523,865), about 400 s; every
    /// other growth solve there ended within 50 steps (pxc-codz).
    pub growth_solve_iterations: usize,
    /// k2 is freed from this many oriented images of the sensor (Proposal 10).
    pub k2_from_images: usize,
    /// Tries of one waiting image. Every adjustment moves the points, so each growth step that
    /// adjusts is a changed input and a try: on phone-28, 5 left images out that a later step
    /// would have oriented (13 against 18 of 28 at the same matches).
    pub max_retries: u32,
    /// The most rounds of the end sequence; the adjustment chain of a group has one segment per
    /// round, and a sequence that settles ends sooner. 20 (3 before pxc-41f3): phone-28 settles
    /// in 2 to 4 rounds, phone-42-checker in 9 to 13.
    pub end_rounds: usize,
    /// Under least squares, an observation that the check after the solve of this round or a
    /// later one rejects stays out for the rest of the end sequence; one rejected sooner is
    /// judged again. From round 1, synthetic-ring24 at 1/2 (3 rounds) moved away from its truth
    /// (centres 0.0108 to 0.0112 % RMS); never, phone-42-checker took up to 15 rounds.
    pub rejections_final_from: usize,
    /// Step setting `auto_terms`: step 2 of the observability test holds a free term outside
    /// the default free set that leaves the image position unfixed (plans/fv/sparse.md §5.6).
    /// Off, every free term is estimated; step 1 (a null direction) still holds.
    pub auto_terms: bool,
    /// Step setting `min_track_length`: the fewest support images of a tie point that the
    /// end sequence keeps (the plan's rule: 2). The growth needs two only: a start pair has
    /// two images.
    pub min_track_length: usize,
    /// The growth of one segment of the reconstruction chain (plans/fv/jobs.md §4.3: a segment
    /// ends at a bounded growth step): the segment ends after the step at which the oriented
    /// images, summed over its steps, reach this number. The cost of a step follows its
    /// oriented images (its adjustments are over them), so a small block grows in one segment
    /// and a large block in a few steps a segment. It changes where a chain is cut, never its
    /// result. 5,000: on fullframe-2047 a step at 1,550 images without a global adjustment takes
    /// about 1.5 s since the revival keeps its refused tracks (pxc-b6wg), and each segment reads
    /// the plan and builds its indices again (about 2 s), so four steps share a segment there; a
    /// segment with a global adjustment of 2,000 images stays under about a minute.
    pub growth_work_per_segment: usize,
    /// The maximum length of the reconstruction chain of a component, in segments: a chain
    /// that reaches it ends `maximum_length`, the images that still wait not oriented with the
    /// reason `segment_limit`.
    pub growth_max_segments: u32,
    /// Step setting `pair_pose`: an image with fewer 2D–3D correspondences than N_min is posed
    /// from a verified pair with an oriented image, its baseline length from the
    /// correspondences (grow.rs `pair_pose`). Off, such an image waits.
    #[serde(default = "yes")]
    pub pair_pose: bool,
    /// The fewest scale inliers (2D–3D correspondences and 2D–2D matches with oriented images
    /// other than the anchor) of a pair-anchored pose: 2 (3 before pxc-ekec; on phone-28 at
    /// detection size 1/4, IMG_5371 has two, and its pose from them is within 0.21 % of the
    /// set size of the reference run's).
    #[serde(default = "two")]
    pub pair_pose_min_points: usize,
    /// A verified pair agrees with the poses of its two images when at least this share of the
    /// tracks that both see lies within the absolute-pose threshold of its epipolar geometry; an
    /// image whose pairs disagree more often than they agree gets no pose
    /// ([`crate::Recon::pairs_refute`]); 0: the pairs are not asked. Measured at 3 px on 768 × 576
    /// photos (pxc-kqne6): on relief, a statue near one plane, the share is at least 0.82 for 95 of
    /// 100 pairs of right cameras, on a shoe at least 0.64, and 0.10 in the median of the pairs
    /// that hold a wrong camera.
    #[serde(default = "half")]
    pub pair_agreement_share: f64,
    /// The most shared tracks of a pair that are read for it, an even sample of them. At the shares
    /// above, 64 tracks tell a right pair from a wrong one by more than two standard deviations
    /// (0.06), and the cost of a large set follows its pairs, not its tracks.
    #[serde(default = "sixty_four")]
    pub pair_agreement_tracks: usize,
    /// The start candidates are tested in the order of their robust matches times the count of
    /// images that the growth forecast reaches from them (grow.rs `forecast`; plans/fv/sparse.md
    /// §5.5 "Start pair"). Off, in the order of their robust matches alone: with a subset of
    /// the pairs the strongest pair can lie in a few images that growth cannot leave.
    #[serde(default = "yes")]
    pub start_by_reach: bool,
    /// When the growth of a start ends, a new start is searched among the images of the
    /// component that it did not reach; each start gives a component with its own frame
    /// (plans/fv/sparse.md §5.5 "Components"). Off, a view-graph component has one start.
    #[serde(default = "yes")]
    pub start_again: bool,
    /// The cap of a tie point's uncertainty ratio (plans/fv/dense.md §5.15, Proposal 1000): a
    /// larger or singular ratio is stored as the cap, marked capped.
    #[serde(default = "thousand")]
    pub uncertainty_ratio_cap: f64,
    /// Step setting `principal_point_per_image`: each image has its own principal point, the
    /// focal length and distortion shared by the images of its sensor (sensor-shift
    /// stabilisation moves the sensor behind the lens from photo to photo; pxc-lpob). Where a
    /// solve frees a sensor's cx and cy (both), it frees each image's offset from them instead;
    /// the sensor's principal point is the mean of its images'. Off, one principal point per
    /// sensor.
    #[serde(default)]
    pub principal_point_per_image: bool,
    /// Step setting `focal_length` = `photo`: each image has its own focal length, the principal
    /// point and distortion its sensor's (a phone lens changes its focal length with its focus
    /// position: photos focused nearer have a longer f; pxc-o8uo). Where a solve frees a
    /// sensor's f, it frees each image's offset from it too, under a prior about the sensor's
    /// f of standard deviation [`Params::focal_length_prior`]. Off, one focal length per sensor.
    #[serde(default)]
    pub focal_length_per_image: bool,
    /// The prior of an image's own focal length ([`Params::focal_length_per_image`]): the
    /// standard deviation of its offset from its sensor's f, as a fraction of that f.
    #[serde(default = "focal_length_prior")]
    pub focal_length_prior: f64,
    /// The kept-base check of a continued run under `base` = `keep` (plans/fv/sparse.md §5.5
    /// "Kept-base check"): a kept camera with at least this many base support observations on
    /// changed tracks (Proposal: 10) disagrees with the added images when more than
    /// [`Params::kept_base_failing_share`] of them no longer pass the final checks (Proposal:
    /// 30 %).
    #[serde(default = "ten")]
    pub kept_base_min_observations: usize,
    #[serde(default = "thirty_percent")]
    pub kept_base_failing_share: f64,
    /// The link decision after the reconstruction ([`crate::link`]; plans/fv/sparse.md §5.5
    /// "Provisional critical links", "Merge with care").
    #[serde(default)]
    pub link: LinkParams,
    /// The trial of the images with no calibration start ([`crate::attach`]).
    #[serde(default)]
    pub no_start: crate::attach::NoStartParams,
    /// The partition into overlapping sub-models ([`crate::partition`]).
    #[serde(default)]
    pub partition: crate::partition::PartitionParams,
    /// The most own images of a sub-model: a view-graph component with more is partitioned
    /// ([`crate::partitions`]); 0, none is (step settings `partition` and `submodel_size`,
    /// resolved by the plan task).
    #[serde(default)]
    pub submodel_size: usize,
    /// Step setting `global_adjustment`: off, the sub-model review mode (plans/fv/sparse.md §5.5
    /// "Sub-model review mode (R1)"): no merged component; one calibration per sensor, held in
    /// the end sequence of each sub-model, which stays a component of its own.
    #[serde(default = "yes")]
    pub global_adjustment: bool,
    /// The track extension with known poses ([`crate::extend`]).
    #[serde(default)]
    pub extend: crate::extend::ExtendParams,
    /// The verification again after a calibration change ([`crate::again`]): step setting
    /// `verify_again`, with the stated amount of a change.
    #[serde(default)]
    pub again: crate::again::AgainParams,
    /// The engine and the values of the global and hybrid engines (the M1-18 trial,
    /// [`crate::global`]); written only when they are not the standard ones, so the plan of the
    /// incremental engine is the same as before the trial.
    #[serde(default, skip_serializing_if = "GlobalParams::is_standard")]
    pub global: GlobalParams,
    pub solve: SolveOptions,
    pub checks: CheckLimits,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            min_pose_inliers: 15,
            pose_spread_cells: 3,
            pose_min_condition: 1e-10,
            pose_threshold_share: 0.004,
            pose_max_iterations: 1000,
            pose_confidence: 0.9999,
            distinct_rotation_deg: 15.0,
            distinct_centre_share: 0.25,
            ambiguity_support_share: 0.9,
            ambiguity_rms_ratio: 1.5,
            start_robust_angle_deg: 2.0,
            start_candidates: 20,
            start_third_candidates: 3,
            start_hard_points: 30,
            start_hard_angle_deg: 2.0,
            start_preferred_points: 100,
            start_preferred_angle_deg: 5.0,
            point_min_angle_deg: 1.5,
            reprojection_cap_share: 0.004,
            outlier_k: 3.0,
            outlier_band: 0.05,
            tie_accuracy: 0.3,
            local_neighbours: 10,
            global_growth_share: 0.10,
            growth_solve_iterations: 50,
            k2_from_images: 10,
            max_retries: 10,
            end_rounds: 20,
            rejections_final_from: 3,
            auto_terms: true,
            min_track_length: 2,
            growth_work_per_segment: 5000,
            growth_max_segments: 1000,
            pair_pose: true,
            pair_pose_min_points: 2,
            pair_agreement_share: half(),
            pair_agreement_tracks: sixty_four(),
            start_by_reach: true,
            start_again: true,
            uncertainty_ratio_cap: 1000.0,
            principal_point_per_image: false,
            focal_length_per_image: false,
            focal_length_prior: focal_length_prior(),
            kept_base_min_observations: 10,
            kept_base_failing_share: 0.30,
            link: LinkParams::default(),
            no_start: crate::attach::NoStartParams::default(),
            partition: crate::partition::PartitionParams::default(),
            submodel_size: 0,
            global_adjustment: true,
            extend: crate::extend::ExtendParams::default(),
            again: crate::again::AgainParams::default(),
            global: GlobalParams::default(),
            solve: SolveOptions::default(),
            checks: CheckLimits::default(),
        }
    }
}

/// The stated values of the link decision: the fit limits of the robust similarity fit and its
/// held-out rule ([`parallaxcraft_geometry::similarity::SimilarityParams`], whose defaults they
/// are, pxc-o0zo), and how the correspondences are split into the fit and the check.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkParams {
    /// Every n-th correspondence in the order of its track ids is held out for the check; the
    /// others make the fit. The two sets share no track (sparse §5.5: "The fit of a link and its
    /// check use disjoint sets of tracks").
    pub check_every: usize,
    /// The Huber knee of the fit on a whitened residual norm (Proposal: 2).
    pub huber: f64,
    /// A whitened residual norm above this is an outlier of the fit (Proposal: 4).
    pub inlier_limit: f64,
    /// The rank test on the seven degrees of freedom of the similarity (Proposal: 1e-10).
    pub condition_limit: f64,
    pub max_iterations: usize,
    /// The fewest inliers of a fit.
    pub min_inliers: usize,
    /// A held-out correspondence is explained when its whitened residual norm is at most this.
    pub held_out_limit: f64,
    /// The fewest held-out correspondences for a decision: with fewer the link stays open.
    pub held_out_min: usize,
    /// The share of the held-out correspondences that the fit must explain, else it is
    /// rejected.
    pub held_out_share: f64,
    /// A loop of parts decided together ([`crate::loops`]): the largest disagreement of an
    /// edge's rotation with the joint rotations, degrees, else the loop does not close.
    pub loop_rotation_deg: f64,
    /// The largest standard deviation of the centre of an image of a loop, over the loop's size
    /// (the RMS distance of its centres from their mean), with which the loop joins: a loop
    /// that its tracks fix less precisely stays open (pxc-9dy0).
    pub loop_precision: f64,
}

impl Default for LinkParams {
    fn default() -> Self {
        let s = parallaxcraft_geometry::similarity::SimilarityParams::default();
        Self {
            check_every: 3,
            huber: s.huber,
            inlier_limit: s.inlier_limit,
            condition_limit: s.condition_limit,
            max_iterations: s.max_iterations,
            min_inliers: s.min_inliers,
            held_out_limit: s.held_out_limit,
            held_out_min: s.held_out_min,
            held_out_share: s.held_out_share,
            loop_rotation_deg: 2.0,
            loop_precision: 0.075,
        }
    }
}

impl LinkParams {
    /// The values of the similarity fit.
    pub fn similarity(&self) -> parallaxcraft_geometry::similarity::SimilarityParams {
        parallaxcraft_geometry::similarity::SimilarityParams {
            huber: self.huber,
            inlier_limit: self.inlier_limit,
            condition_limit: self.condition_limit,
            max_iterations: self.max_iterations,
            min_inliers: self.min_inliers,
            held_out_limit: self.held_out_limit,
            held_out_min: self.held_out_min,
            held_out_share: self.held_out_share,
        }
    }
}

/// The engine behind the stage (plans/fv/sparse.md §5.5: three engines behind `Reconstructor`).
/// The incremental engine is the default until the M1-18 trial shows a better choice (D23.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Engine {
    #[default]
    Incremental,
    /// Rotation averaging, global positions of cameras and points, then the adjustment
    /// ([`crate::global`]).
    Global,
    /// Global rotations, then incremental growth ([`crate::global::hybrid_rotations`]).
    Hybrid,
}

/// The stated values of the global and hybrid engines (row M1-18; [`crate::global`]). Choices
/// of this package where the plan gives no number: the GLOMAP values where its paper states
/// them (Pan et al. 2024: a Huber loss, a random start in [-1, 1]), the rest named here.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalParams {
    pub engine: Engine,
    /// The rotation averaging ([`crate::rotavg`]).
    pub rotation: crate::rotavg::RotationParams,
    /// The rotations of the pairs and the calibration that they are read with
    /// ([`crate::evidence`]).
    pub evidence: crate::evidence::EvidenceParams,
    /// The Huber knee of the position residual `|v − d (X − c)|` (unit rays: about the sine of
    /// the angle between the ray and the direction to the point).
    pub position_huber: f64,
    /// The most Levenberg–Marquardt iterations of the position solve.
    pub position_iterations: usize,
    /// The rank test of the position solve: the smallest over the largest eigenvalue of its
    /// Jacobi-scaled reduced camera system, the gauge removed (the value of the link decision's
    /// rank test, [`LinkParams::condition_limit`]).
    pub position_condition_limit: f64,
    /// Rounds of points again and the adjustment after the position solve.
    pub adjust_rounds: usize,
    /// The hybrid: a pose solved with the averaged rotation keeps a rotation within this of it
    /// after its refinement (degrees), else the image waits.
    pub hybrid_rotation_deg: f64,
}

impl Default for GlobalParams {
    fn default() -> Self {
        Self {
            engine: Engine::Incremental,
            rotation: crate::rotavg::RotationParams::default(),
            evidence: crate::evidence::EvidenceParams::default(),
            position_huber: 0.1,
            position_iterations: 100,
            position_condition_limit: 1e-10,
            adjust_rounds: 3,
            hybrid_rotation_deg: 5.0,
        }
    }
}

impl GlobalParams {
    /// The standard values: the incremental engine and the defaults of the others.
    pub fn is_standard(&self) -> bool {
        *self == Self::default()
    }
}

fn yes() -> bool {
    true
}

fn thousand() -> f64 {
    1000.0
}

/// The default prior of an image's own focal length: 0.1 % of its sensor's f. Measured (pxc-o8uo,
/// sensor -> photo): at 0.1 % the refocused close-ups of phone-42-checker keep their own f and the
/// synthetic truth sets lose least (0.5 % worsened ring24 rotations 0.007 -> 0.125 deg).
fn focal_length_prior() -> f64 {
    0.001
}

fn two() -> usize {
    2
}

fn half() -> f64 {
    0.5
}

fn sixty_four() -> usize {
    64
}

fn ten() -> usize {
    10
}

fn thirty_percent() -> f64 {
    0.30
}

impl Params {
    /// The limits of the observability test: [`Params::checks`], without the step 2 limit when
    /// `auto_terms` is off.
    pub fn observability_limits(&self) -> CheckLimits {
        if self.auto_terms {
            self.checks
        } else {
            CheckLimits { position_sigma_px: f64::INFINITY, ..self.checks }
        }
    }

    /// These values with the method of the reduced system set for the solves and for the checks
    /// (plans/fv/sparse.md §5.6 "The large problem": factored where it fits the memory budget,
    /// else matrix-free; the stage chooses it from the size of the problem).
    pub fn with_reduced(self, reduced: ReducedMethod) -> Self {
        Self {
            solve: SolveOptions { reduced, ..self.solve },
            checks: CheckLimits { reduced, ..self.checks },
            ..self
        }
    }
}
