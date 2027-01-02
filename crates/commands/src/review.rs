//! The review of an orientation (app subplan §6.5 "Review panes (D9)", "Quality values";
//! plans/fv/dense.md §5.15 "Review data (D9)"): the read-only answers of `orientation.review`,
//! `orientation.cameras` and `orientation.quality`, which the GUI's Review pane, the CLI and MCP
//! show alike. Every value is read from the records the adjustment stored; each comes with its
//! unit and the count it comes from, and a value that is not stored is `None` ("not available"),
//! never 0.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A correlation of two calibration terms is strong from this absolute value on (Proposal: the
/// pane marks it, the CLI lists it).
pub const STRONG_CORRELATION: f64 = 0.9;

/// A value of each tie point (plans/fv/dense.md §5.15 "per tie point").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointValue {
    /// The largest reprojection error over its images, pixels.
    #[default]
    MaxErrorPx,
    /// The largest reprojection error divided by the feature scale.
    MaxErrorNormalised,
    /// The number of oriented images that see it.
    Images,
    /// The largest triangulation angle, degrees.
    AngleDeg,
    /// The mean feature scale of its observations, full-image pixels.
    MeanScalePx,
    /// The longest over the shortest axis of its error ellipsoid for fixed cameras.
    UncertaintyRatio,
}

impl PointValue {
    pub const ALL: [PointValue; 6] = [
        PointValue::MaxErrorPx,
        PointValue::MaxErrorNormalised,
        PointValue::Images,
        PointValue::AngleDeg,
        PointValue::MeanScalePx,
        PointValue::UncertaintyRatio,
    ];

    /// The words of the value.
    pub fn label(self) -> &'static str {
        match self {
            PointValue::MaxErrorPx => "Largest reprojection error",
            PointValue::MaxErrorNormalised => "Largest reprojection error, normalised",
            PointValue::Images => "Image count",
            PointValue::AngleDeg => "Largest triangulation angle",
            PointValue::MeanScalePx => "Mean feature scale",
            PointValue::UncertaintyRatio => "Uncertainty ratio",
        }
    }

    /// The unit of the value (empty: no unit).
    pub fn unit(self) -> &'static str {
        match self {
            PointValue::MaxErrorPx | PointValue::MeanScalePx => "px",
            PointValue::AngleDeg => "°",
            PointValue::Images => "images",
            PointValue::MaxErrorNormalised | PointValue::UncertaintyRatio => "",
        }
    }

    /// The direction a filter of this value usually takes (plans/fv/dense.md §5.15: the image
    /// count keeps points with fewer images, the others keep the values above a threshold).
    pub fn filter_note(self) -> &'static str {
        match self {
            PointValue::Images => {
                "A low image count is the weak side: set a maximum to show the points seen by few images."
            }
            _ => "A high value is the weak side: set a minimum to show the points above it.",
        }
    }
}

/// What the tie points of a page of `orientation.points` are coloured by: `photo`, their colours in
/// the photos, or the name of a quality value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum TiePointColour {
    Photo(PhotoColour),
    Value(PointValue),
}

impl TiePointColour {
    /// The colours of the photos.
    pub const PHOTO: Self = Self::Photo(PhotoColour::Photo);
}

impl Default for TiePointColour {
    fn default() -> Self {
        Self::Value(PointValue::default())
    }
}

/// The colour of a tie point in the photos: the mean of the colours of its observations
/// (plans/fv/sparse.md §5.2), the same as in the point export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PhotoColour {
    Photo,
}

/// Whether an answer of `orientation.points` coloured by `photo` has the colours.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoColours {
    /// A page of tie points gives the colour of each (`tie_point_colours`).
    Ready,
    /// The engine is making them (the first view of this orientation); the page has none: ask
    /// again.
    Making,
    /// They cannot be had, with the reason.
    NotAvailable(String),
}

/// How the tie points of a page of `orientation.points` are coloured, and the shown range: the
/// points whose value is in `min..=max` (each bound a number, absent: open). A point with no
/// value is shown only with no range. The range changes only what is drawn, never a total;
/// `photo` is no number and takes none.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointColouring {
    pub value: TiePointColour,
    #[serde(default)]
    pub min: Option<String>,
    #[serde(default)]
    pub max: Option<String>,
}

impl PointColouring {
    /// The colours of the photos, every point shown.
    pub fn photo() -> Self {
        Self { value: TiePointColour::PHOTO, min: None, max: None }
    }
}

/// The column the camera table is sorted by (`orientation.cameras`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CameraSort {
    #[default]
    Image,
    Projections,
    RmsPx,
    MeanPx,
    P95Px,
    MaxPx,
    RmsNormalised,
    MaxNormalised,
    PositionSigma,
    RotationSigma,
}

impl CameraSort {
    pub const ALL: [CameraSort; 10] = [
        CameraSort::Image,
        CameraSort::Projections,
        CameraSort::RmsPx,
        CameraSort::MeanPx,
        CameraSort::P95Px,
        CameraSort::MaxPx,
        CameraSort::RmsNormalised,
        CameraSort::MaxNormalised,
        CameraSort::PositionSigma,
        CameraSort::RotationSigma,
    ];
}

/// Reprojection numbers of a set of observations: pixels with the full camera model, not
/// weighted, over the support set; the values divided by the feature scale apart, never mixed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ErrorNumbers {
    /// The observations they come from (projections).
    pub count: u64,
    pub rms_px: f64,
    pub mean_px: f64,
    pub p50_px: f64,
    pub p90_px: f64,
    pub p95_px: f64,
    pub max_px: f64,
    pub rms_normalised: f64,
    pub p50_normalised: f64,
    pub p90_normalised: f64,
    pub p95_normalised: f64,
    pub max_normalised: f64,
}

/// One row of the camera table.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraRow {
    /// The image id.
    pub image: u64,
    /// The tie points the camera sees in the support set, and its error numbers over them.
    pub tie_points: u64,
    pub errors: ErrorNumbers,
    /// The largest standard deviation of the camera centre along a scene axis, in units of the
    /// component, and of its rotation about a camera axis, degrees, from the stored pose
    /// covariance (its datum and label are the review's); none: not available.
    pub position_sigma: Option<f64>,
    pub rotation_sigma_deg: Option<f64>,
}

/// One calibration term of a sensor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TermRow {
    /// `f`, `cx`, ... `b2`.
    pub term: String,
    pub value: f64,
    /// `px`, or empty for the k and p terms.
    pub unit: String,
    /// The saved state: `free`, `free_from_given_start`, `fixed_by_user`, `fixed_by_default`.
    pub saved: String,
    /// What the final solve did with it: `estimated`, `fixed_by_user`, `fixed_by_default`,
    /// `held_not_observable`, `not_adjusted_outside_solve_scope`,
    /// `not_adjusted_observability_not_established`.
    pub state: String,
    /// The group the pane lists it in: `free` (estimated), `fixed` (fixed by the user or by
    /// default, with its value), `held` (held at its start value because the data does not fix
    /// it, with the reason in `state`).
    pub group: String,
    /// The standard deviation of an estimated term, as the adjustment stored it (see
    /// [`SensorReview::sigma_label`]); none for a term not estimated.
    pub sigma: Option<f64>,
}

/// The ring of the radial residual profile (pixels): the middle radius, the mean radial part of
/// the residual (outward positive), its standard error, the RMS of the radial and of the
/// tangential part, and the observation count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RadialRow {
    pub radius_px: f64,
    pub mean_px: f64,
    pub standard_error_px: f64,
    pub rms_px: f64,
    pub tangential_rms_px: f64,
    pub count: u64,
}

/// The calibration review of one sensor (plans/fv/dense.md §5.15 "per sensor").
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SensorReview {
    /// The sensor id.
    pub sensor: String,
    /// `frame` or `fisheye`.
    pub model: String,
    pub width: u32,
    pub height: u32,
    /// The 13 terms, in the stored order.
    pub terms: Vec<TermRow>,
    /// What the standard deviations are: a priori from the observation weights, not scaled by
    /// the variance factor, with σ0² of the last solve when it is known.
    pub sigma_label: String,
    /// The correlation matrix of the estimated terms, row-major, in the order of `estimated`.
    pub estimated: Vec<String>,
    pub correlation: Vec<f64>,
    /// The pairs of estimated terms with |ρ| ≥ [`STRONG_CORRELATION`].
    pub strong: Vec<(String, String, f64)>,
    /// The largest standard deviation of a projected image position from the estimated terms,
    /// pixels; none: not available.
    pub position_sigma_px: Option<f64>,
    /// The valid region: its radius about the principal point (pixels), whether it covers the
    /// image, and the share of the image area outside it.
    pub valid_radius_px: f64,
    pub covers_image: bool,
    pub outside_share: f64,
    /// The residual grid: columns × rows cells, each the mean residual vector (pixels) and the
    /// observation count.
    pub grid_columns: u32,
    pub grid_rows: u32,
    pub grid: Vec<[f64; 3]>,
    /// The residuals by distance from the principal point.
    pub radial: Vec<RadialRow>,
    /// The warning of a radial residual pattern that the model does not explain; none: no
    /// pattern found, or no profile stored.
    pub radial_warning: Option<String>,
    /// The warning that the camera model does not project the lens, with what to change; none:
    /// nothing found.
    pub model_warning: Option<String>,
    /// The distortion of the terms over the image: on a grid of `distortion_columns` ×
    /// `distortion_rows` ideal pixel positions (cell centres), the displacement (pixels) from
    /// the same model with no distortion terms to the full model; none outside the valid region.
    pub distortion_columns: u32,
    pub distortion_rows: u32,
    pub distortion: Vec<Option<[f64; 2]>>,
    /// The distortion along the line from the principal point to the farthest corner: radius
    /// and radial displacement, pixels.
    pub distortion_profile: Vec<[f64; 2]>,
}

/// An adjustment with fewer tie points (plans/fv/sparse.md §5.6 "Fewer tie points for the large
/// problem"): the tie-point limit it used (a minimum per image), the method of its reduced
/// system, the points it adjusted of the group's whole set, the tracks it left out and the tie
/// points triangulated from them after it, and the memory estimates in MiB with the whole set and
/// as it ran.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TiePointReductionView {
    pub limit: u32,
    pub method: String,
    pub adjusted_points: u64,
    pub all_points: u64,
    pub deferred_tracks: u64,
    pub triangulated_points: u64,
    pub memory_whole_mib: u64,
    pub memory_reduced_mib: u64,
}

/// The record of the last solve of the component's group.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SolveView {
    pub round: u32,
    /// `converged`, `stalled`, `singular`, or `maximum_length`.
    pub stop: String,
    pub iterations: u64,
    /// σ0² over the solved set, and its degrees of freedom; none: not available (no
    /// redundancy).
    pub sigma0_squared: Option<f64>,
    pub degrees_of_freedom: i64,
    /// σ0² is approximate: robust weights, or observations rejected before the solve.
    pub sigma0_approximate: bool,
    pub loss: String,
}

/// The review of one component of an orientation (`orientation.review`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReviewView {
    /// The orientation (its product header) and the component shown, with the components it
    /// has; each component is in its own frame.
    pub orientation: String,
    pub component: u32,
    pub components: Vec<u32>,
    /// The frame of the component's numbers.
    pub frame: String,
    pub cameras: u64,
    pub tie_points: u64,
    /// Over the support set of the component.
    pub errors: ErrorNumbers,
    /// The observation set settled within the round limit of the end sequence.
    pub settled: bool,
    /// The smallest eigenvalue ratio of the rank check.
    pub rank_ratio: f64,
    /// The datum and label of the camera precision (`inner_minimum_trace` or `fixed_camera`
    /// with its reason; scaled by σ0² or not); none with `covariance_note` the reason.
    pub covariance_datum: Option<String>,
    pub covariance_note: String,
    /// The last solve of the component's group; none: not stored.
    pub solve: Option<SolveView>,
    /// When the group's adjustment used fewer tie points than the match stage selected (its
    /// whole set did not fit the node's memory): what it did. None: the whole set was adjusted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tie_point_reduction: Option<TiePointReductionView>,
    /// The sensors of the component's cameras.
    pub sensors: Vec<SensorReview>,
    /// The eligible images of the orientation that are not oriented.
    pub not_oriented: u64,
}

/// A histogram of a tie-point value with its percentiles (`orientation.quality`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QualityView {
    pub orientation: String,
    pub component: u32,
    pub value: PointValue,
    /// The unit of the value (empty: none).
    pub unit: String,
    /// The tie points of the component; those with the value; those without (not available).
    pub total: u64,
    pub with_value: u64,
    pub not_available: u64,
    /// Why the value is not available, when it is not for some points.
    pub not_available_reason: Option<String>,
    /// The points whose value is the cap (the uncertainty ratio of a point whose normal matrix
    /// is singular or whose ratio is above the cap): counted with the value, at the cap.
    #[serde(default)]
    pub capped: u64,
    /// The histogram over every point with the value (never a sample): `bins` counts of equal
    /// width from `low` to `high`.
    pub low: Option<f64>,
    pub high: Option<f64>,
    pub bins: Vec<u64>,
    /// The 5th, 25th, 50th, 75th, 95th and 99th percentiles and the largest value.
    pub percentiles: Vec<(String, f64)>,
    /// The range of the colour scale of the 3D view: the smallest value to the 99th percentile
    /// (a larger value takes the top colour).
    pub scale: Option<[f64; 2]>,
    /// The points that a shown range keeps (all of them with no range); the totals above do not
    /// change with it.
    pub shown: u64,
}
