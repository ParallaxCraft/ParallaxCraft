//! The adjustment of one adjustment group with the bounded end sequence and its hard checks
//! (plans/fv/sparse.md §5.5 "One calibration per sensor", "End"; §5.6).
//!
//! Each round: triangulate every track again, filter until nothing more is removed, compute
//! the valid regions again, run the observability test, solve the whole group once (one
//! joint solve, each component with its own gauge), then compute the published regions and
//! the support set (the observations that pass the final checks) and the term states again.
//! The round count is the one limit of the region updates, the filters, and the outlier
//! rounds. A group whose solve does not converge publishes nothing. After a solve the hard
//! checks run on the support set with no edit: finite geometry, points with two support
//! observations, pose validity, connectivity, and the rank of the undamped gauge-fixed system
//! with the effective free variables of the solve. A component that fails them is removed (a
//! component that separates is split) and the rest is solved again inside the same limit; with
//! no round left the group is not published. A last solve that passes but whose set or term
//! states still change is published as "observation set not settled" (partial), with both
//! observation sets. A solve that stops at the edge of the valid region it used
//! ([`StopReason::RegionEdge`]) keeps its values for the next round, which computes the regions
//! again; on the last round it is a solve that did not converge.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use parallaxcraft_ba::StopReason;
use parallaxcraft_ba::analysis::{
    CheckSystem, CovarianceDatum, HoldReason, Observability, camera_covariance, null_bodies, observability,
    point_uncertainty, rank_check, variance_factor,
};
use parallaxcraft_ba::lm::{self, residuals, robust_spread};
use parallaxcraft_ba::{
    Loss, LossKind, Problem, Progress, ReducedMethod, SolveError, SolveOptions, SolveReport, SolveState,
};
use parallaxcraft_camera::Camera;
use parallaxcraft_types::sensor::{EffectiveTermState, FrameTerm, FrameTermStates, FrameTerms, TermState};
use parallaxcraft_types::{ChainStatus, Pose};
use serde::{Deserialize, Serialize};

use crate::model::{
    Built, Ctx, Point, PointKey, Recon, RefutedGroup, build, outliers, outliers_by_limit_held, reject,
};
use crate::{PointRecord, PoseBits, pose_bits, pose_from_bits};

/// The pose of an oriented image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePose {
    pub image: u32,
    pub pose: Pose,
    /// The image's own principal-point offset from its sensor's published cx, cy, pixels
    /// ([`crate::Params::principal_point_per_image`]); zero when it has none.
    #[serde(default, skip_serializing_if = "is_zero_offset")]
    pub principal: [f64; 2],
    /// The image's own focal-length offset from its sensor's published f, pixels
    /// ([`crate::Params::focal_length_per_image`]); zero when it has none.
    #[serde(default, skip_serializing_if = "is_zero_focal")]
    pub focal: f64,
}

fn is_zero_offset(d: &[f64; 2]) -> bool {
    *d == [0.0, 0.0]
}

fn is_zero_focal(d: &f64) -> bool {
    *d == 0.0
}

/// A published tie point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TiePoint {
    pub track: u32,
    pub x: [f64; 3],
    /// The images whose observation passes the final checks (the set later stages use).
    pub support: Vec<u32>,
    /// The images whose observation the last solve used.
    pub solved: Vec<u32>,
    /// Review numbers over the support set: the largest reprojection error in pixels and
    /// divided by the feature scale, the largest triangulation angle, the mean feature scale.
    pub max_error_px: f64,
    pub max_error_normalised: f64,
    pub angle_deg: f64,
    pub mean_scale: f64,
    /// The uncertainty ratio over the support set with the cameras held fixed
    /// ([`point_uncertainty`]); `None` where it is not available.
    pub uncertainty_ratio: Option<f64>,
    /// The ratio is the cap (singular, or above the cap).
    pub uncertainty_capped: bool,
    /// The location id of each support observation ([`crate::ObsIn::location`]), in `support`
    /// order: with the image, its identity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locations: Vec<u32>,
    /// The other observations of the track: image, location id, and whether the image is a
    /// camera of the component (the observation was rejected) or not (not oriented).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<(u32, u32, bool)>,
    /// The support images whose observation the orientation added to the track
    /// ([`crate::ObsIn::added`]), with its pixel: the matches product's track does not hold it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<(u32, [f64; 2])>,
}

/// Reprojection numbers of one observation set, in pixels (not weighted, the full camera
/// model) and divided by the feature scale.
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
    /// Percentiles divided by the feature scale (each percentile of its own unit's values).
    pub p50_normalised: f64,
    pub p90_normalised: f64,
    pub p95_normalised: f64,
}

/// The review numbers of one image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageReview {
    pub image: u32,
    pub tie_points: u64,
    pub residuals: Residuals,
}

/// A published component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentResult {
    /// The gauge: the reference image and the scale image with the held distance.
    pub reference: u32,
    pub scale_image: Option<u32>,
    pub images: Vec<ImagePose>,
    pub points: Vec<TiePoint>,
    /// The observation set settled within the round limit.
    pub settled: bool,
    /// Over the support set.
    pub residuals: Residuals,
    pub per_image: Vec<ImageReview>,
    /// The rank check: the smallest eigenvalue ratio (a lower bound with the stated probability
    /// for a matrix-free check), and the record of its method (the text of
    /// [`parallaxcraft_ba::analysis::RankMethod`]).
    pub rank_ratio: f64,
    pub rank_method: String,
    /// The camera covariance of the last solve with its datum; `Err` with the reason when it is
    /// not available.
    pub covariance: Result<CameraCovariance, String>,
    /// Under a kept base: the kept-base check of each kept camera of the component that has the
    /// stated count of base support observations on changed tracks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_check: Vec<KeptCheck>,
}

/// The pose covariances of the cameras of a component (plans/fv/sparse.md §5.6 "Quality
/// numbers"), from the last solve: its observations, its loss, its free terms (conditional on
/// the fixed and held terms).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraCovariance {
    /// `inner_minimum_trace` (minimum trace over the camera centres) or `fixed_camera`.
    pub datum: String,
    /// The fixed-camera datum: its reference image and scale image, and why the inner datum is
    /// not used.
    pub reference: Option<u32>,
    pub scale_image: Option<u32>,
    pub reason: Option<String>,
    /// The eigenvalue ratio of the datum matrix of the centres (lengths relative to their RMS
    /// distance from the centroid).
    pub datum_ratio: f64,
    /// Scaled by σ0² of the last solve (the per-kind factors agree: one kind); unscaled when σ0
    /// is not available.
    pub scaled: bool,
    /// Per image: the 6 × 6 covariance of its pose increment, row-major: the rotation (left
    /// increment about the camera axes, radians), then the centre (scene frame, units of the
    /// reconstruction).
    pub poses: Vec<(u32, Vec<f64>)>,
}

/// The residuals over the image of one sensor: a grid of about 100 cells along width plus
/// height, each the mean residual vector weighted by one over the feature scale.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidualGrid {
    pub columns: u32,
    pub rows: u32,
    /// Per cell, row-major: mean dx, mean dy (pixels), observation count.
    pub cells: Vec<[f64; 3]>,
}

/// The published calibration of a sensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorResult {
    pub sensor: usize,
    pub terms: FrameTerms,
    /// The valid region computed from these terms.
    pub valid_radius: f64,
    pub covers_image: bool,
    pub saved: FrameTermStates,
    pub effective: Vec<(FrameTerm, EffectiveTermState)>,
    /// A priori standard deviations of the estimated terms (unscaled: the variance factor is
    /// given apart), with their correlations (row-major).
    pub sigma: Vec<(FrameTerm, f64)>,
    pub correlation: Vec<f64>,
    /// The largest standard deviation of the projected image position, pixels.
    pub position_sigma_px: Option<f64>,
    pub residual_grid: ResidualGrid,
    /// The residuals of the sensor by distance from the principal point, and whether they show
    /// a radial pattern that the model does not explain.
    pub radial: RadialProfile,
}

/// The radial residual profile of a sensor (plans/fv/dense.md §5.15, plans/fv/sparse.md §5.1:
/// after orientation the review shows a radial pattern that the model does not explain, with a
/// warning): the support observations of the sensor in [`RADIAL_BINS`] rings of equal width
/// from the principal point to the farthest image corner. Each ring gives the mean radial part
/// of the residual vector (projected minus observed, outward positive, weights one over the
/// feature scale as in the residual grid), its standard error, and the weighted RMS of the
/// radial and of the tangential part (shown beside it; the warning reads the mean: a held k1
/// widened both parts alike in the synthetic case of
/// `review_data_shows_a_held_distortion_and_a_bad_camera`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadialProfile {
    pub bins: Vec<RadialBin>,
    /// A ring of at least [`RADIAL_MIN_COUNT`] observations shows a radial residual that the
    /// model does not explain: a mean at least [`RADIAL_MIN_PX`] pixels,
    /// [`RADIAL_STANDARD_ERRORS`] standard errors and [`RADIAL_SHARE_OF_RMS`] of the ring's
    /// radial RMS.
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
    pub tangential_rms_px: f64,
    pub count: u64,
}

/// The rings of a radial profile.
pub const RADIAL_BINS: usize = 10;
/// The fewest observations of a ring that can raise the radial warning.
pub const RADIAL_MIN_COUNT: u64 = 30;
/// The smallest mean radial residual that raises the warning, pixels (Proposal).
pub const RADIAL_MIN_PX: f64 = 0.1;
/// The standard errors by which the mean must differ from zero (Proposal).
pub const RADIAL_STANDARD_ERRORS: f64 = 4.0;
/// The smallest share of the ring's RMS that the mean must reach: a systematic part that the
/// spread does not hide (Proposal).
pub const RADIAL_SHARE_OF_RMS: f64 = 0.2;

/// The radial profile of residual vectors `(observed pixel, residual, weight)` of an image of
/// `width` × `height` pixels with the principal point `pp` in the pixel frame.
pub fn radial_profile(
    width: u32,
    height: u32,
    pp: nalgebra::Vector2<f64>,
    observations: impl IntoIterator<Item = (nalgebra::Vector2<f64>, nalgebra::Vector2<f64>, f64)>,
) -> RadialProfile {
    let (w, h) = (f64::from(width), f64::from(height));
    let corners = [(-0.5, -0.5), (w - 0.5, -0.5), (-0.5, h - 0.5), (w - 0.5, h - 0.5)];
    let reach =
        corners.iter().map(|&(x, y)| ((x - pp.x).powi(2) + (y - pp.y).powi(2)).sqrt()).fold(0.0, f64::max);
    if !(reach.is_finite() && reach > 0.0) {
        return RadialProfile::default();
    }
    let ring = reach / RADIAL_BINS as f64;
    // Per ring: (weight, radial part, tangential part).
    let mut rings: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); RADIAL_BINS];
    for (pixel, residual, weight) in observations {
        let d = pixel - pp;
        let rho = d.norm();
        if !(rho.is_finite() && rho > 0.0 && weight.is_finite() && weight > 0.0) {
            continue;
        }
        let k = ((rho / ring) as usize).min(RADIAL_BINS - 1);
        let u = d / rho;
        rings[k].push((weight, residual.dot(&u), residual.x * u.y - residual.y * u.x));
    }
    let mut unexplained = false;
    let bins = rings
        .iter()
        .enumerate()
        .map(|(k, obs)| {
            let radius_px = (k as f64 + 0.5) * ring;
            let sw: f64 = obs.iter().map(|o| o.0).sum();
            if obs.is_empty() || sw <= 0.0 {
                return RadialBin { radius_px, ..RadialBin::default() };
            }
            let mean = obs.iter().map(|(w, x, _)| w * x).sum::<f64>() / sw;
            let rms = (obs.iter().map(|(w, x, _)| w * x * x).sum::<f64>() / sw).sqrt();
            let tangential = (obs.iter().map(|(w, _, y)| w * y * y).sum::<f64>() / sw).sqrt();
            let se = obs.iter().map(|(w, x, _)| (w * (x - mean)).powi(2)).sum::<f64>().sqrt() / sw;
            let count = obs.len() as u64;
            let m = mean.abs();
            unexplained |= count >= RADIAL_MIN_COUNT
                && m >= RADIAL_MIN_PX
                && m >= RADIAL_STANDARD_ERRORS * se
                && m >= RADIAL_SHARE_OF_RMS * rms;
            RadialBin {
                radius_px,
                mean_px: mean,
                standard_error_px: se,
                rms_px: rms,
                tangential_rms_px: tangential,
                count,
            }
        })
        .collect();
    RadialProfile { bins, unexplained }
}

/// The record of one solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveRecord {
    pub round: u32,
    pub stop: String,
    pub iterations: u64,
    pub accepted: u64,
    pub start_cost: f64,
    pub final_cost: f64,
    /// σ0² and its degrees of freedom over the solved set; `None`: not available.
    pub variance_factor: Option<(f64, i64)>,
    /// σ0² is approximate: the solve had robust weights, or observations were rejected before
    /// it in the end sequence.
    pub variance_approximate: bool,
    /// The loss (`least_squares`, `huber`, `cauchy`) and its scale c in whitened units.
    pub loss: String,
    pub loss_scale: Option<f64>,
    /// Image observations of the solve and their mean squared whitened residual per
    /// coordinate (the per-kind value; approximate: the redundancy is not split by kind).
    pub image_points: u64,
    pub image_points_mean_square: f64,
    /// The rejections of this round: by the filter before the solve, and by the check after it
    /// by its limit (normalised, image-size cap; one above both counts in both).
    pub rejected_before: u64,
    pub rejected_normalised: u64,
    pub rejected_cap: u64,
    /// The method of the reduced system (`factored`, `matrix_free`) and the inner solves of
    /// `matrix_free`: count, iterations, ended at the limit or stagnated, failed.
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

/// The outcome of one adjustment group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupResult {
    /// `None` when the group publishes; else why it does not.
    pub failure: Option<String>,
    pub components: Vec<ComponentResult>,
    pub sensors: Vec<SensorResult>,
    pub not_oriented: BTreeMap<u32, String>,
    pub solves: Vec<SolveRecord>,
    /// Under a kept base: why the scoped solve with this run's images did not publish, when the
    /// group published its kept part alone (plans/fv/sparse.md §5.5 "Continuing an
    /// orientation"); this run's images of the group are then not oriented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scoped_failure: Option<String>,
}

/// The kept-base check of one kept camera (plans/fv/sparse.md §5.5 "Kept-base check").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeptCheck {
    pub image: u32,
    /// Its base support observations on changed tracks, and those of them that no longer pass
    /// the final checks.
    pub checked: u32,
    pub failing: u32,
    /// More than the stated share fail: the camera disagrees with the added images.
    pub disagrees: bool,
}

fn stop_name(s: StopReason) -> &'static str {
    match s {
        StopReason::Converged => "converged",
        StopReason::Stalled => "stalled",
        StopReason::RegionEdge => "region_edge",
        StopReason::Flat => "flat",
        StopReason::Singular => "singular",
        StopReason::MaxIterations => "maximum_length",
    }
}

/// The calibration of a sensor in one part, with what the choice of a copy counts
/// ([`CalibrationChoice`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CalibrationCopy {
    pub sensor: usize,
    pub camera: Camera,
    /// Its valid region covers the image.
    pub covers: bool,
    /// The active observations of the part's images of the sensor.
    pub observations: usize,
}

impl CalibrationCopy {
    /// The copies of a part.
    pub(crate) fn of(ctx: &Ctx<'_>, part: &Recon) -> Vec<Self> {
        let copy = |(&sensor, camera): (&usize, &Camera)| {
            let of_sensor = part.poses.keys().filter(|i| ctx.image_sensor.get(i) == Some(&sensor));
            let (w, h) = camera.size_wh();
            let covers = Camera::new(parallaxcraft_camera::CameraModel::model(camera), w, h, *camera.terms())
                .is_ok_and(|c| c.covers_image());
            let observations = of_sensor.map(|i| part.active_count(ctx, *i)).sum();
            Self { sensor, camera: *camera, covers, observations }
        };
        part.cameras.iter().map(copy).collect()
    }
}

/// The one copy of each sensor over parts that come in their order: that whose valid region
/// covers the image, then that with the most image observations, then that of the first part
/// (sparse §5.5 "Calibration of a merged model").
#[derive(Clone, Debug, Default)]
pub(crate) struct CalibrationChoice(BTreeMap<usize, CalibrationCopy>);

impl CalibrationChoice {
    /// The copies of the next part.
    pub(crate) fn add(&mut self, copies: &[CalibrationCopy]) {
        for c in copies {
            let better = |b: &CalibrationCopy| {
                c.observations > 0 && (c.covers, c.observations) > (b.covers, b.observations)
            };
            if self.0.get(&c.sensor).is_none_or(better) {
                self.0.insert(c.sensor, *c);
            }
        }
    }

    pub(crate) fn get(&self, sensor: &usize) -> Option<&Camera> {
        self.0.get(sensor).map(|c| &c.camera)
    }
}

/// Merges the reconstructions of the components of one group: one calibration per sensor
/// ([`CalibrationChoice`]).
pub fn merge(ctx: &Ctx<'_>, parts: &[Recon]) -> Recon {
    let mut out = Recon {
        cameras: BTreeMap::new(),
        poses: BTreeMap::new(),
        component_of: BTreeMap::new(),
        references: vec![],
        points: BTreeMap::new(),
        principal: BTreeMap::new(),
        focal: BTreeMap::new(),
    };
    let mut choice = CalibrationChoice::default();
    for part in parts {
        choice.add(&CalibrationCopy::of(ctx, part));
    }
    out.cameras = choice.0.into_iter().map(|(s, c)| (s, c.camera)).collect();
    for part in parts {
        let c = out.references.len();
        if let Some(r) = part.references.first() {
            out.references.push(*r);
        }
        for (&i, p) in &part.poses {
            out.poses.insert(i, *p);
            out.component_of.insert(i, c);
        }
        // A part is one component: its points are those of component `c` of the group. A track
        // that two parts see keeps a point in each.
        for (key, p) in &part.points {
            out.points.insert((key.0, c), p.clone());
        }
    }
    // An image's own principal point stays where its part had it, now an offset from the
    // group's copy of its sensor.
    for part in parts {
        for (&i, d) in &part.principal {
            let s = ctx.image_sensor.get(&i);
            let (Some(own), Some(group)) =
                (s.and_then(|s| part.cameras.get(s)), s.and_then(|s| out.cameras.get(s)))
            else {
                continue;
            };
            let (a, b) = (own.terms(), group.terms());
            out.principal.insert(i, d + nalgebra::Vector2::new(a.cx - b.cx, a.cy - b.cy));
        }
        // Its own focal length too.
        for (&i, d) in &part.focal {
            let s = ctx.image_sensor.get(&i);
            let (Some(own), Some(group)) =
                (s.and_then(|s| part.cameras.get(s)), s.and_then(|s| out.cameras.get(s)))
            else {
                continue;
            };
            out.focal.insert(i, d + own.terms().f - group.terms().f);
        }
    }
    out
}

trait SizeWh {
    fn size_wh(&self) -> (u32, u32);
}

impl SizeWh for Camera {
    fn size_wh(&self) -> (u32, u32) {
        use parallaxcraft_camera::CameraModel;
        self.size()
    }
}

/// The images of each component, by component index.
fn members(recon: &Recon) -> BTreeMap<usize, BTreeSet<u32>> {
    let mut m: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for (&i, &c) in &recon.component_of {
        m.entry(c).or_default().insert(i);
    }
    m
}

/// Removes a component: its images become not oriented with the reason.
fn drop_component(recon: &mut Recon, comp: usize, reason: &str, not_oriented: &mut BTreeMap<u32, String>) {
    let images: Vec<u32> = recon.component_of.iter().filter(|(_, c)| **c == comp).map(|(i, _)| *i).collect();
    for i in images {
        recon.remove_image(i);
        not_oriented.insert(i, reason.to_string());
    }
    recon.prune_points();
}

/// Keeps each component's reference valid; a component with fewer than two images is dropped.
pub(crate) fn fix_references(recon: &mut Recon, not_oriented: &mut BTreeMap<u32, String>) {
    let m = members(recon);
    for c in 0..recon.references.len() {
        match m.get(&c) {
            Some(set) if set.len() >= 2 => {
                if !set.contains(&recon.references[c])
                    && let Some(first) = set.first()
                {
                    recon.references[c] = *first;
                }
            }
            Some(_) => drop_component(recon, c, "component_too_small", not_oriented),
            None => {}
        }
    }
}

/// Takes the images that their verified pairs refute ([`Recon::refuted_groups`]) out of the state.
/// A component that they leave with fewer than the three images of a start block goes too: one
/// pair alone holds it.
fn leave_refuted(
    ctx: &Ctx<'_>,
    recon: &mut Recon,
    refuted: Vec<RefutedGroup>,
    not_oriented: &mut BTreeMap<u32, String>,
) {
    let touched: BTreeSet<usize> = refuted.iter().map(|g| g.component).collect();
    for group in refuted {
        for &i in &group.images {
            recon.remove_image(i);
            not_oriented.insert(i, group.reason());
        }
    }
    for (c, images) in members(recon) {
        if touched.contains(&c) && images.len() < 3 && !images.iter().any(|i| ctx.held(*i)) {
            drop_component(recon, c, "refuted_by_pairs (fewer than three images left)", not_oriented);
        }
    }
    recon.prune_points();
    fix_references(recon, not_oriented);
}

/// The loss of the points of a round: the loss of the solves, its scale from the active
/// observations of the state the round starts from by the rule of the solve
/// ([`parallaxcraft_ba::LossKind`]). The points are triangulated and refitted under the loss
/// that the solve adjusts them with, so the filter before the solve judges an observation at
/// the point the solve gives: a least-squares point is pulled toward an observation that the
/// robust solve leaves above the limit, so the filter kept it, the solve put it back over the
/// limit, and the set never settled (pxc-hbfn). A point of two observations that disagree is
/// still not fixed by a robust loss (Huber is flat along the split of the disagreement, Cauchy
/// has a saddle at the even split): the retriangulation takes the even split and the solve
/// another, so under a robust loss an observation that a solve rejects stays out for the rest
/// of the sequence. Least squares has one minimum there, the retriangulation gives the solve's
/// point, and a rejected observation is judged again in the first rounds, while the solution
/// still moves; from round [`crate::Params::rejections_final_from`] it stays out too, as
/// observations near the limit went and came back round after round (pxc-41f3).
fn point_loss(ctx: &Ctx<'_>, recon: &Recon) -> Loss {
    let solve = &ctx.params.solve;
    if solve.loss == LossKind::LeastSquares {
        return Loss::LEAST_SQUARES;
    }
    let built = build(ctx, recon, None, &BTreeMap::new());
    let mut lengths: Vec<f64> = residuals(&built.problem)
        .iter()
        .zip(&built.problem.observations)
        .filter_map(|(r, o)| r.map(|r| r.norm() / o.sigma))
        .collect();
    Loss { kind: solve.loss, c: solve.loss_scale * robust_spread(&mut lengths).max(1.0) }
}

/// Triangulates every track again from the adjusted poses, in each component apart, under the
/// round's loss (a robust loss from the point the last solve gave): a track that two components
/// see gives a point in each, from that component's observations.
fn retriangulate(ctx: &Ctx<'_>, recon: &mut Recon, loss: &Loss, kept_out: &BTreeSet<(u32, u32)>) {
    let mut tracks = Vec::new();
    for (ti, _) in ctx.input.tracks.iter().enumerate().filter(|(ti, t)| t.selected && ctx.in_scope(*ti)) {
        let comps: BTreeSet<usize> =
            ctx.track_obs[ti].keys().filter_map(|i| recon.component_of.get(i).copied()).collect();
        tracks.extend(comps.into_iter().map(|c| (ti, c)));
    }
    recon.points = recon.new_points(ctx, &tracks, loss, kept_out, false).into_iter().collect();
}

/// Filters until nothing more is removed: outliers, points with fewer observations than the
/// minimum track length (two by default), poses that fail the pose-validity rule. A rejection
/// refits its point under the round's loss. Returns the count of rejected observations and the
/// observations that left: the rejected ones and those of the points that the rejections left
/// with rays too close.
fn filter(
    ctx: &Ctx<'_>,
    recon: &mut Recon,
    not_oriented: &mut BTreeMap<u32, String>,
    loss: &Loss,
) -> (u64, Vec<(u32, u32)>) {
    let mut rejected = 0;
    let mut left = Vec::new();
    for _ in 0..20 {
        let bad = outliers(ctx, &build(ctx, recon, None, &BTreeMap::new()));
        rejected += bad.len() as u64;
        reject(recon, &bad);
        let refit: BTreeSet<_> = bad.iter().map(|(track, image)| recon.key_of(*track, *image)).collect();
        left.extend(bad.iter().copied());
        recon.refit(ctx, &refit, loss);
        // A point that the rejections left with rays too close to fix its depth goes too, with
        // its observations.
        let flat = recon.below_angle(ctx, &refit);
        for k in &flat {
            if let Some(p) = recon.points.get_mut(k) {
                p.on = false;
                left.extend(std::mem::take(&mut p.active).into_iter().map(|i| (k.0, i)));
            }
        }
        let pruned = recon.prune_short(ctx.params.min_track_length) + flat.len();
        // Each pose on its own, on the threads of the task, in image order: on gopro-415 this
        // test on one thread was the largest serial part of the end rounds (pxc-ooow).
        let images: Vec<u32> = recon.poses.keys().copied().collect();
        let invalid = recon.invalid_poses(ctx, &images);
        for (i, e) in &invalid {
            recon.remove_image(*i);
            not_oriented.insert(*i, format!("pose_invalid_after_filtering: {e}"));
        }
        fix_references(recon, not_oriented);
        if bad.is_empty() && pruned == 0 && invalid.is_empty() {
            break;
        }
    }
    (rejected, left)
}

/// The observability test on a built problem: the free terms per sensor and the held ones.
type Held = BTreeMap<usize, Vec<(FrameTerm, HoldReason)>>;

fn observe(ctx: &Ctx<'_>, built: &Built) -> (Option<Held>, Option<Observability>) {
    observe_with(ctx, built, None)
}

/// [`observe`] on the check system of `built`'s problem, when there is one.
fn observe_with(
    ctx: &Ctx<'_>,
    built: &Built,
    system: Option<&CheckSystem>,
) -> (Option<Held>, Option<Observability>) {
    let limits = ctx.params.observability_limits();
    let tested = match system {
        Some(s) => s.observability(&built.problem, &limits),
        None => observability(&built.problem, &limits),
    };
    match tested {
        Ok(o @ Observability::Established { .. }) => {
            let mut held: Held = BTreeMap::new();
            if let Observability::Established { held: h, .. } = &o {
                for (gt, why) in h {
                    held.entry(built.sensors[gt.sensor]).or_default().push((gt.term, *why));
                }
            }
            (Some(held), Some(o))
        }
        _ => (None, None),
    }
}

/// The least number of points that two parts of a component share to be joined: three points not
/// on one line fix the similarity between the two frames; with two, the rotation about the line
/// through them is free, a null direction of the joint system. Not tunable: geometry. On
/// fullframe-2047 (C3 end round 3, pxc-61ta) 33 images joined to the other 1,740 by two points made
/// the solve creep along that rotation to the iteration limit.
const LINK_POINTS: u32 = 3;

/// The connected parts of a component (sparse §5.5 "End", connectivity): its images joined
/// through the points of the state that two of them see, where two parts are joined only by
/// [`LINK_POINTS`] points that both see. The kept cameras of one base component are joined
/// through their kept points, which a continued state does not hold.
fn parts_of(ctx: &Ctx<'_>, recon: &Recon, comp: usize) -> Vec<BTreeSet<u32>> {
    let images: Vec<u32> = recon.component_of.iter().filter(|(_, c)| **c == comp).map(|(i, _)| *i).collect();
    let mut kept: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for i in &images {
        if let Some(&b) = ctx.hold.base_of.get(i) {
            kept.entry(b).or_default().push(*i);
        }
    }
    let seen: Vec<Vec<u32>> = recon
        .points
        .values()
        .filter(|p| p.on && p.active.len() >= 2)
        .map(|p| p.active.iter().copied().collect())
        .collect();
    let kept: Vec<Vec<u32>> = kept.into_values().collect();
    rigid_parts(&images, &seen, &kept)
}

/// The parts of `images` (in increasing order) that the points join, each point given by the
/// images that see it (others ignored): passes that count the points each two parts share and
/// join the parts that share [`LINK_POINTS`], until a pass joins none. Each group of `joined` is
/// one part from the start. The parts are in the order of their smallest image.
fn rigid_parts(images: &[u32], points: &[Vec<u32>], joined: &[Vec<u32>]) -> Vec<BTreeSet<u32>> {
    let index = |i: &u32| images.binary_search(i).ok();
    let mut parent: Vec<usize> = (0..images.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    // The smaller index is the root: the parts do not depend on the order of the joins.
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let (a, b) = (root(parent, a), root(parent, b));
        if a != b {
            parent[a.max(b)] = a.min(b);
        }
        a != b
    };
    for group in joined {
        let ids: Vec<usize> = group.iter().filter_map(index).collect();
        for w in ids.windows(2) {
            union(&mut parent, w[0], w[1]);
        }
    }
    let mut points: Vec<Vec<usize>> = points
        .par_iter()
        .map(|p| p.iter().filter_map(index).collect::<Vec<usize>>())
        .filter(|p| p.len() >= 2)
        .collect();
    // The root of `i` without changing `parent`, for the passes on the threads.
    fn find(parent: &[usize], mut i: usize) -> usize {
        while parent[i] != i {
            i = parent[i];
        }
        i
    }
    type Shared = std::collections::HashMap<(usize, usize), u32>;
    loop {
        // The parts that each point joins, then the points that each two parts share, on the
        // threads of the task: whole counts, so the same on any number of threads (pxc-ooow).
        let roots: Vec<Vec<usize>> = points
            .par_iter()
            .map(|p| {
                let mut roots: Vec<usize> = p.iter().map(|&i| find(&parent, i)).collect();
                roots.sort_unstable();
                roots.dedup();
                roots
            })
            .collect();
        let shared: Shared = roots
            .par_iter()
            .fold(Shared::new, |mut shared, roots| {
                for (k, &a) in roots.iter().enumerate() {
                    for &b in &roots[k + 1..] {
                        *shared.entry((a, b)).or_default() += 1;
                    }
                }
                shared
            })
            .reduce(Shared::new, |mut a, b| {
                for (k, n) in b {
                    *a.entry(k).or_default() += n;
                }
                a
            });
        // A point whose images are in one part joins nothing more: parts only grow.
        let mut joins = roots.iter().map(|r| r.len() > 1);
        points.retain(|_| joins.next().unwrap_or(false));
        let mut grew = false;
        for (&(a, b), &n) in &shared {
            if n >= LINK_POINTS {
                grew |= union(&mut parent, a, b);
            }
        }
        if !grew {
            break;
        }
    }
    let mut parts: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for (k, &i) in images.iter().enumerate() {
        let r = root(&mut parent, k);
        parts.entry(r).or_default().insert(i);
    }
    parts.into_values().collect()
}

/// The hard checks of one component on the support state but the rank (checked for the
/// group, [`group_rank`]). `Err` names the failed check.
fn hard_checks(ctx: &Ctx<'_>, support: &Recon, comp: usize) -> Result<(), String> {
    let images: Vec<u32> =
        support.component_of.iter().filter(|(_, c)| **c == comp).map(|(i, _)| *i).collect();
    let finite = images.iter().all(|i| {
        support.poses.get(i).is_some_and(|p| {
            let (q, t) = p.to_parts();
            q.iter().chain(t.iter()).all(|v| v.is_finite())
        })
    }) && support.points.values().all(|p| p.x.iter().all(|v| v.is_finite()))
        && support.cameras.values().all(|c| c.terms().to_array().iter().all(|v| v.is_finite()));
    if !finite {
        return Err("geometry_not_finite".into());
    }
    if let Some((i, e)) = support.invalid_poses(ctx, &images).first() {
        return Err(format!("pose_invalid_in_final_support: image {i}: {e}"));
    }
    if parts_of(ctx, support, comp).len() > 1 {
        return Err("component_separates".into());
    }
    Ok(())
}

/// Why the rank check of a group failed ([`group_rank`]), with the reason.
enum RankFail {
    /// Points whose own support observations do not determine them (by key): the system
    /// itself was not checked.
    Points(Vec<PointKey>, String),
    /// The components to blame, each with the parts that its null directions leave rigid
    /// ([`null_parts`]; empty: the whole component fails).
    Components(Vec<(usize, Vec<BTreeSet<u32>>)>, String),
}

/// The rank check of the group's support set with the free terms of the last solve, one gauge
/// per component (sparse §5.5 "End": the observations that pass the final checks, the
/// effective free variables of the last solve). `Ok` gives the eigenvalue ratio and the record
/// of the method. When it is not established, `Err` names the points that their observations do
/// not determine, else the components to blame: those whose own geometry has the defect with the
/// sensor terms fixed, each with the parts that its null directions leave rigid, else every
/// component whole (the defect is in shared terms).
fn group_rank(
    ctx: &Ctx<'_>,
    support: &Recon,
    (built, system): (&Built, Option<&CheckSystem>),
) -> Result<(f64, String), RankFail> {
    let check = |built: &Built, system: Option<&CheckSystem>| {
        let checked = match system {
            Some(s) => s.rank_check(&built.problem, &ctx.params.checks),
            None => rank_check(&built.problem, &ctx.params.checks),
        };
        match checked {
            Ok(r) if r.established => Ok((r.system_ratio, r.method.to_string())),
            Ok(r) => {
                let weak = r.weak_points.iter().filter_map(|&k| built.tracks.get(k).copied()).collect();
                Err((weak, format!("rank_not_established: {}", r.reason.unwrap_or_default())))
            }
            Err(e) => Err((Vec::new(), format!("rank_not_established: {e}"))),
        }
    };
    let reason = match check(built, system) {
        Ok(ratio) => return Ok(ratio),
        Err((weak, reason)) if !weak.is_empty() => return Err(RankFail::Points(weak, reason)),
        Err((_, reason)) => reason,
    };
    let comps: Vec<usize> = members(support).into_keys().collect();
    let mut own = Vec::new();
    for &c in &comps {
        // The component alone: its images, and its points (a point is keyed by its component).
        let mut single = support.clone();
        single.poses.retain(|i, _| support.component_of.get(i) == Some(&c));
        single.principal.retain(|i, _| support.component_of.get(i) == Some(&c));
        single.focal.retain(|i, _| support.component_of.get(i) == Some(&c));
        single.component_of.retain(|_, k| *k == c);
        single.points.retain(|k, _| k.1 == c);
        single.prune_short(ctx.params.min_track_length);
        let alone = build(ctx, &single, None, &BTreeMap::new());
        if check(&alone, None).is_err() {
            own.push((c, null_parts(ctx, &alone)));
        }
    }
    Err(RankFail::Components(
        if own.is_empty() { comps.into_iter().map(|c| (c, Vec::new())).collect() } else { own },
        reason,
    ))
}

/// The rigid parts of one component whose own system has a null direction (`alone`: the
/// component with its sensor terms fixed; [`null_bodies`]), in the order of their smallest
/// image, so that it splits into them and loses only the images that no part of two holds, not
/// every image (pxc-62b2: a loop of two parts and a chain, each joined to the next by two-view
/// tracks alone, lost all 28 images to the relative scale of the three). Empty, the whole
/// component, when nothing splits: no direction found, one part, no part of two images; under a
/// kept base (a kept camera is never moved, and this run's images leave as before); and when
/// the checks are matrix-free (the stage chose that for a reduced system too large to form, and
/// the search forms and factors it).
fn null_parts(ctx: &Ctx<'_>, alone: &Built) -> Vec<BTreeSet<u32>> {
    if ctx.params.checks.reduced == ReducedMethod::MatrixFree || alone.images.iter().any(|i| ctx.held(*i)) {
        return Vec::new();
    }
    let Ok(bodies) = null_bodies(&alone.problem, &ctx.params.checks) else { return Vec::new() };
    let mut parts: Vec<BTreeSet<u32>> =
        bodies.iter().map(|b| b.iter().map(|&j| alone.images[j]).collect()).collect();
    if parts.len() < 2 || parts.iter().all(|p| p.len() < 2) {
        return Vec::new();
    }
    parts.sort_by_key(|p| p.first().copied());
    parts
}

/// The work of the end sequence of a group between two rounds, in memory.
struct Work {
    recon: Recon,
    not_oriented: BTreeMap<u32, String>,
    solves: Vec<SolveRecord>,
    /// The images of the group when the sequence began.
    group_images: BTreeSet<u32>,
    /// The next round, from 1.
    round: usize,
    /// (Track id, image) of the observations that the check after a solve rejected: they
    /// stay out for the rest of the sequence ([`point_loss`]).
    kept_out: BTreeSet<(u32, u32)>,
    /// Under a kept base: why the scoped solve failed, once the rounds go on with the kept part
    /// alone ([`Work::fail`]).
    fallback: Option<String>,
    /// The segment of the chain that reads this work, from 1.
    segment: u32,
    /// The solve of round `round`, when a segment ended inside it ([`SolveCut`]).
    cut: Option<Box<SolveCut>>,
}

/// The state of the end sequence of a group between two rounds, in the stored form (the
/// segment state of the adjustment chain, plans/fv/jobs.md §4.3). Every calibration copy is
/// rebuilt from its terms with the sensor's image size, as each round does before it reads one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndState {
    /// The next round, from 1.
    pub round: u32,
    pub group_images: Vec<u32>,
    /// The calibration of each sensor (index, terms).
    pub sensors: Vec<(usize, FrameTerms)>,
    /// The poses by their bits ([`crate::pose_bits`]).
    pub poses: Vec<(u32, PoseBits)>,
    /// The component of each image, and the gauge reference image of each component.
    pub component_of: Vec<(u32, usize)>,
    pub references: Vec<u32>,
    pub points: Vec<PointRecord>,
    /// The principal-point offset of each image that has its own ([`Recon::principal`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub principal: Vec<(u32, [f64; 2])>,
    /// The focal-length offset of each image that has its own ([`Recon::focal`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub focal: Vec<(u32, f64)>,
    pub not_oriented: Vec<(u32, String)>,
    pub solves: Vec<SolveRecord>,
    /// (Track id, image) of the observations that the check after a solve rejected.
    pub kept_out: Vec<(u32, u32)>,
    /// Under a kept base: why the scoped solve failed, when the rounds go on with the kept part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// The segment of the chain that reads this state, from 1: a round whose solve is cut
    /// takes more than one, and under a kept base the rounds may begin again.
    pub segment: u32,
    /// The solve of round `round`, when the segment before ended inside it: the values above
    /// are those the round's filter left for the solve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<Box<SolveCut>>,
}

/// A solve of an end round cut between two of its steps: the segment of the adjustment chain
/// ended inside it (plans/fv/jobs.md §4.3 "Long sequential work is a chain of segments": a
/// segment ends at a fixed number of attempted solver iterations; pxc-zxvj). With the values of
/// its state, which are those the round's filter left for the solve, it holds what the rest of
/// the round reads: the problem built from them again takes the values that the solve reached,
/// and the solve goes on from its state ([`lm::solve_segment`]) to the same bits as a solve that
/// was never cut.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveCut {
    /// The terms the checks of the round look at, per sensor.
    pub candidates: Vec<(usize, Vec<FrameTerm>)>,
    /// The terms the solve frees, per sensor.
    pub free: Vec<(usize, Vec<FrameTerm>)>,
    /// What the observability test before the solve held; none: it was not established.
    pub held: Option<HeldRecord>,
    /// The observations the filter before the solve rejected.
    pub rejected_before: u64,
    /// (Track id, image) of the observations that passed the check of the round before,
    /// sorted (an array of the stored state).
    pub passed: Vec<(u32, u32)>,
    /// The values of the solve: the terms of each sensor of the problem, in its order.
    pub sensors: Vec<FrameTerms>,
    /// The pose (by its bits), principal-point offset and focal-length offset of each camera of
    /// the problem, in its order.
    pub cameras: Vec<(PoseBits, [f64; 2], f64)>,
    /// Each point of the problem, in its order, with its track and component (an array of the
    /// stored state; no active images).
    pub points: Vec<PointRecord>,
    /// The state of the solve between its steps.
    pub solver: SolveState,
    /// The segments that ended inside this solve so far, this one included.
    pub cuts: u64,
}

/// The terms that the observability test held, per sensor, in the stored form.
pub type HeldRecord = Vec<(usize, Vec<(FrameTerm, HoldReason)>)>;

/// What the solve of a round needs from the work before it, and what the checks after it read.
struct Before {
    candidates: BTreeMap<usize, Vec<FrameTerm>>,
    free: BTreeMap<usize, Vec<FrameTerm>>,
    held: Option<Held>,
    passed: Vec<(u32, u32)>,
    rejected_before: u64,
    /// The segments that ended inside the solve before this one.
    cuts: u64,
}

impl SolveCut {
    fn new(before: Before, solved: &Built, solver: SolveState) -> Self {
        let p = &solved.problem;
        SolveCut {
            candidates: before.candidates.into_iter().collect(),
            free: before.free.into_iter().collect(),
            held: before.held.map(|h| h.into_iter().collect()),
            rejected_before: before.rejected_before,
            passed: before.passed,
            sensors: p.sensors.iter().map(|s| *s.camera.terms()).collect(),
            cameras: p
                .cameras
                .iter()
                .map(|c| (pose_bits(&c.pose), [c.principal.x, c.principal.y], c.focal))
                .collect(),
            points: (solved.tracks.iter().zip(&p.points))
                .map(|(key, x)| PointRecord {
                    track: key.0,
                    component: key.1,
                    x: [x.x, x.y, x.z],
                    active: vec![],
                    on: true,
                })
                .collect(),
            solver,
            cuts: before.cuts + 1,
        }
    }

    /// The work before the solve, the problem at the values the solve reached, and its state.
    fn resume(self, ctx: &Ctx<'_>, recon: &Recon) -> Result<(Before, Built, SolveState), String> {
        let before = Before {
            candidates: self.candidates.into_iter().collect(),
            free: self.free.into_iter().collect(),
            held: self.held.map(|h| h.into_iter().collect()),
            passed: self.passed,
            rejected_before: self.rejected_before,
            cuts: self.cuts,
        };
        let mut solved = build(ctx, recon, None, &before.free);
        let p = &mut solved.problem;
        let sizes = (p.sensors.len(), p.cameras.len(), p.points.len());
        if sizes != (self.sensors.len(), self.cameras.len(), self.points.len()) {
            return Err(format!(
                "the cut solve has {} sensors, {} cameras and {} points; its state builds {sizes:?}",
                self.sensors.len(),
                self.cameras.len(),
                self.points.len()
            ));
        }
        for (s, terms) in p.sensors.iter_mut().zip(&self.sensors) {
            // The region the solve held: that of the terms before it, with the terms it reached.
            if s.camera.terms() != terms {
                s.camera = s.camera.with_terms(*terms).map_err(|e| e.to_string())?;
            }
        }
        for (c, (pose, principal, focal)) in p.cameras.iter_mut().zip(&self.cameras) {
            c.pose = pose_from_bits(pose)?;
            c.principal = nalgebra::Vector2::from(*principal);
            c.focal = *focal;
        }
        for ((x, key), v) in p.points.iter_mut().zip(&solved.tracks).zip(&self.points) {
            if (v.track, v.component) != (key.0, key.1) {
                return Err(format!(
                    "the cut solve has the point of track {} where its state builds {}",
                    v.track, key.0
                ));
            }
            *x = nalgebra::Vector3::from(v.x);
        }
        Ok((before, solved, self.solver))
    }
}

impl Work {
    fn state(&self) -> EndState {
        let r = &self.recon;
        EndState {
            round: self.round as u32,
            group_images: self.group_images.iter().copied().collect(),
            sensors: r.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(),
            poses: r.poses.iter().map(|(i, p)| (*i, pose_bits(p))).collect(),
            component_of: r.component_of.iter().map(|(i, c)| (*i, *c)).collect(),
            references: r.references.clone(),
            points: r
                .points
                .iter()
                .map(|(key, p)| PointRecord {
                    track: key.0,
                    component: key.1,
                    x: [p.x.x, p.x.y, p.x.z],
                    active: p.active.iter().copied().collect(),
                    on: p.on,
                })
                .collect(),
            principal: r.principal_record(),
            focal: r.focal_record(),
            not_oriented: self.not_oriented.iter().map(|(i, s)| (*i, s.clone())).collect(),
            solves: self.solves.clone(),
            kept_out: self.kept_out.iter().copied().collect(),
            fallback: self.fallback.clone(),
            segment: self.segment,
            cut: self.cut.clone(),
        }
    }

    fn from_state(ctx: &Ctx<'_>, state: &EndState) -> Result<Self, String> {
        let mut cameras = BTreeMap::new();
        for (s, terms) in &state.sensors {
            let sensor = ctx.input.sensors.get(*s).ok_or_else(|| format!("no sensor {s}"))?;
            let camera = Camera::new(sensor.model, sensor.width, sensor.height, *terms)
                .map_err(|e| format!("sensor {s}: {e}"))?;
            cameras.insert(*s, camera);
        }
        let points = state
            .points
            .iter()
            .map(|p| {
                let point = Point {
                    x: nalgebra::Vector3::from(p.x),
                    active: p.active.iter().copied().collect(),
                    on: p.on,
                };
                ((p.track, p.component), point)
            })
            .collect();
        Ok(Self {
            recon: Recon {
                cameras,
                poses: state.poses.iter().map(|(i, bits)| Ok((*i, pose_from_bits(bits)?))).collect::<Result<
                    _,
                    String,
                >>(
                )?,
                component_of: state.component_of.iter().copied().collect(),
                references: state.references.clone(),
                points,
                principal: Recon::principal_from(&state.principal),
                focal: Recon::focal_from(&state.focal),
            },
            not_oriented: state.not_oriented.iter().cloned().collect(),
            solves: state.solves.clone(),
            group_images: state.group_images.iter().copied().collect(),
            round: state.round as usize,
            kept_out: state.kept_out.iter().copied().collect(),
            fallback: state.fallback.clone(),
            segment: state.segment,
            cut: state.cut.clone(),
        })
    }

    /// The end of a group that does not publish. Under a kept base, the first such end of the
    /// scoped solve leaves this run's images of the group not oriented and goes on with the kept
    /// part alone, its changed tracks triangulated from the kept cameras (plans/fv/sparse.md
    /// §5.5 "Continuing an orientation": an unsuccessful scoped solve publishes the kept part):
    /// `None`, the rounds begin again.
    fn fail(
        &mut self,
        ctx: &Ctx<'_>,
        reason: String,
        status: ChainStatus,
    ) -> Option<(GroupResult, ChainStatus)> {
        let kept = self.recon.poses.keys().any(|i| ctx.held(*i));
        let targets: Vec<u32> = self.recon.poses.keys().copied().filter(|i| !ctx.held(*i)).collect();
        if !ctx.hold.any() || self.fallback.is_some() || !kept || targets.is_empty() {
            return Some((self.fail_all(reason), status));
        }
        for i in targets {
            self.recon.remove_image(i);
            self.not_oriented.insert(i, format!("kept_base_only: {reason}"));
        }
        self.recon.prune_points();
        fix_references(&mut self.recon, &mut self.not_oriented);
        self.fallback = Some(reason);
        self.round = 1;
        self.kept_out.clear();
        None
    }

    /// The end of a group with no publication: every image of the group that is oriented, or
    /// that has no reason yet, gets this one.
    fn fail_all(&mut self, reason: String) -> GroupResult {
        let mut not_oriented = std::mem::take(&mut self.not_oriented);
        for i in &self.group_images {
            if self.recon.poses.contains_key(i) || !not_oriented.contains_key(i) {
                not_oriented.insert(*i, reason.clone());
            }
        }
        GroupResult {
            failure: Some(reason),
            components: vec![],
            sensors: vec![],
            not_oriented,
            solves: std::mem::take(&mut self.solves),
            scoped_failure: self.fallback.take(),
        }
    }
}

/// How one round of the end sequence ended.
#[derive(Clone, Debug, PartialEq)]
pub enum RoundEnd {
    /// The next round runs from this state.
    Continue(EndState),
    /// The group's end, with the chain status: `converged` for a settled observation set,
    /// `maximum_length` for a last round that published with a set not settled, the solver's
    /// stop for a solve that did not converge, and `stalled` for every other end with no
    /// publication.
    Done(GroupResult, ChainStatus),
}

fn chain_status(stop: StopReason) -> ChainStatus {
    match stop {
        StopReason::Converged => ChainStatus::Converged,
        StopReason::Stalled | StopReason::RegionEdge | StopReason::Flat => ChainStatus::Stalled,
        StopReason::Singular => ChainStatus::Singular,
        StopReason::MaxIterations => ChainStatus::MaximumLength,
    }
}

/// The solve of an end round, from the start or from the state of a cut (`resume`): with
/// `flat_ends` a solve whose cost no longer moves ends there ([`StopReason::Flat`]), for the
/// round's check to look at what holds it. With `steps` it pauses after that many attempted
/// steps of this segment ([`Progress::Paused`]); `None` runs it to its end.
fn solve_round(
    problem: &mut Problem,
    options: &SolveOptions,
    flat_ends: bool,
    mut resume: Option<SolveState>,
    steps: Option<usize>,
) -> Result<Progress, SolveError> {
    let options = if flat_ends { *options } else { SolveOptions { flat_window: 0, ..*options } };
    loop {
        let pause_at = steps.map(|n| resume.as_ref().map_or(0, |s| s.iterations) + n.max(1));
        match lm::solve_segment(problem, &options, resume.as_ref(), pause_at)? {
            Progress::Paused(s) if steps.is_none() => resume = Some(*s),
            end => return Ok(end),
        }
    }
}

/// The start of the end sequence of one group: its reconstructions merged; `parts` in
/// component order.
pub fn end_begin(ctx: &Ctx<'_>, parts: &[Recon]) -> EndState {
    begin(ctx, parts).state()
}

fn begin(ctx: &Ctx<'_>, parts: &[Recon]) -> Work {
    let mut recon = merge(ctx, parts);
    // A reconstruction whose calibration copy is not the one that the group starts from has
    // poses and points that fit its own copy. They are fitted to the group's copy first, the
    // calibration held (its cameras and points alone): else the filter of round 1 judges them
    // by a calibration they were not made with, before any solve, and removes what the joint
    // solve would have kept. The limit of that filter is a multiple of the group's RMS, so a
    // large reconstruction sets it for a small one (phone-28 with an order window of 10: a
    // block of five images whose own f was 3 % off the group's lost so many observations that
    // its system had a null direction, and a block of three fell under the pose validity,
    // pxc-gzq). A fit that does not converge changes nothing.
    for part in parts {
        let own = |(s, c): (&usize, &Camera)| recon.cameras.get(s).is_none_or(|g| g.terms() == c.terms());
        if part.cameras.iter().all(own) {
            continue;
        }
        let free: BTreeSet<u32> = part.poses.keys().copied().collect();
        let mut built = build(ctx, &recon, Some(&free), &BTreeMap::new());
        if lm::solve(&mut built.problem, &ctx.params.solve).is_ok_and(|r| r.stop == StopReason::Converged) {
            crate::model::write_back(&mut recon, &built);
        }
    }
    let group_images = recon.poses.keys().copied().collect();
    Work {
        recon,
        not_oriented: BTreeMap::new(),
        solves: Vec::new(),
        group_images,
        round: 1,
        kept_out: BTreeSet::new(),
        fallback: None,
        segment: 1,
        cut: None,
    }
}

/// One segment of the adjustment chain from its stored state: one round of the end sequence,
/// or with `steps` the part of it up to that many attempted steps of its solve, which the next
/// segment continues ([`SolveCut`]). A chain cut inside its solves ends with the result of one
/// that never was.
pub fn end_round(ctx: &Ctx<'_>, state: &EndState, steps: Option<usize>) -> Result<RoundEnd, String> {
    let mut work = Work::from_state(ctx, state)?;
    Ok(match round(ctx, &mut work, steps)? {
        Some((result, status)) => RoundEnd::Done(result, status),
        None => {
            work.segment += 1;
            RoundEnd::Continue(work.state())
        }
    })
}

/// Adjusts one group; `parts` are the reconstructions of its components, in component order.
pub fn adjust_group(ctx: &Ctx<'_>, parts: &[Recon]) -> GroupResult {
    let mut work = begin(ctx, parts);
    loop {
        // Never cut, so never a stored cut to read.
        match round(ctx, &mut work, None) {
            Ok(Some((result, _))) => return result,
            Ok(None) => {}
            Err(e) => return work.fail_all(e),
        }
    }
}

/// What the triangulation after a reduced adjustment did ([`triangulate_after`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AfterRecord {
    /// The tracks it was given: those that the adjustment left out.
    pub tracks: u64,
    /// The tie points it published, and their support observations.
    pub points: u64,
    pub observations: u64,
}

/// The tracks that a reduced adjustment left out (plans/fv/sparse.md §5.6 "Fewer tie points for
/// the large problem"; `deferred`: track indices of the input of `ctx`, which selects them),
/// each triangulated in every published component it has two observations in, with the cameras
/// and the calibration of `result` held: the rules of a new point ([`Recon::new_points`]; its
/// two-view rule also sees the published points) under the loss of the last solve, then the
/// filter of the end sequence but its pose rule (outliers, refit, track length) and the
/// support rule of the publication, on batches of `batch` tracks in index order (so its memory
/// is that of a batch). Their tie points have no solved image (`solved` is empty: triangulated
/// afterwards); the review numbers of the components stay those of the adjusted points.
pub fn triangulate_after(
    ctx: &Ctx<'_>,
    result: &mut GroupResult,
    deferred: &[usize],
    batch: usize,
) -> AfterRecord {
    let mut record = AfterRecord { tracks: deferred.len() as u64, ..AfterRecord::default() };
    if result.failure.is_some() || deferred.is_empty() {
        return record;
    }
    let Some(skeleton) = held_cameras(ctx, result) else { return record };
    let kind = |name: &str| [LossKind::Huber, LossKind::Cauchy].into_iter().find(|k| k.name() == name);
    let loss = match result.solves.last().and_then(|s| Some((kind(&s.loss)?, s.loss_scale?))) {
        Some((kind, c)) => Loss { kind, c },
        None => Loss::LEAST_SQUARES,
    };
    // The published points, for the two-view rule of a new point.
    let mut held = skeleton.clone();
    for (c, comp) in result.components.iter().enumerate() {
        for p in &comp.points {
            let point = Point {
                x: nalgebra::Vector3::from(p.x),
                active: p.support.iter().copied().collect(),
                on: true,
            };
            held.points.insert((p.track, c), point);
        }
    }
    let comps = members(&skeleton);
    let none = BTreeSet::new();
    let mut added: Vec<Vec<TiePoint>> = vec![Vec::new(); result.components.len()];
    for chunk in deferred.chunks(batch.max(1)) {
        let mut tracks = Vec::new();
        for &ti in chunk {
            let Some(seen) = ctx.track_obs.get(ti) else { continue };
            let of: BTreeSet<usize> =
                seen.keys().filter_map(|i| skeleton.component_of.get(i).copied()).collect();
            tracks.extend(of.into_iter().map(|c| (ti, c)));
        }
        let mut part = skeleton.clone();
        part.points = held.new_points(ctx, &tracks, &loss, &none, false).into_iter().collect();
        for _ in 0..20 {
            let bad = outliers(ctx, &build(ctx, &part, None, &BTreeMap::new()));
            reject(&mut part, &bad);
            let refit: BTreeSet<PointKey> = bad.iter().map(|(t, i)| part.key_of(*t, *i)).collect();
            part.refit(ctx, &refit, &loss);
            let pruned = part.prune_short(ctx.params.min_track_length);
            if bad.is_empty() && pruned == 0 {
                break;
            }
        }
        let after = build(ctx, &part, None, &BTreeMap::new());
        let rejected: BTreeSet<(u32, u32)> = outliers(ctx, &after).into_iter().collect();
        let res = residuals(&after.problem);
        let mut per_obs = BTreeMap::new();
        for (k, key) in after.keys.iter().enumerate() {
            if let (false, Some(r)) = (rejected.contains(key), res[k]) {
                let ti = ctx.track_index.get(&key.0).copied().unwrap_or(0);
                per_obs.insert(*key, (r.norm(), r.norm() / ctx.feature_scale(ti, key.1), r));
            }
        }
        let after_index: BTreeMap<(u32, u32), usize> =
            after.keys.iter().enumerate().map(|(k, key)| (*key, k)).collect();
        let solved = BTreeSet::new();
        let judged = Support { per_obs: &per_obs, solved: &solved, after: &after, after_index: &after_index };
        for (&(id, c), p) in part.points.iter().filter(|(_, p)| p.on) {
            let (Some(imgs), Some(out)) = (comps.get(&c), added.get_mut(c)) else { continue };
            if let Some((point, _)) = tie_point(ctx, &part, (id, c), p, imgs, &judged) {
                record.points += 1;
                record.observations += point.support.len() as u64;
                out.push(point);
            }
        }
    }
    for (comp, points) in result.components.iter_mut().zip(added) {
        comp.points.extend(points);
        comp.points.sort_by_key(|p| p.track);
    }
    record
}

/// The cameras of a published result, each component with its own index, and no points.
fn held_cameras(ctx: &Ctx<'_>, result: &GroupResult) -> Option<Recon> {
    let mut cameras = BTreeMap::new();
    for s in &result.sensors {
        let sensor = ctx.input.sensors.get(s.sensor)?;
        cameras.insert(s.sensor, Camera::new(sensor.model, sensor.width, sensor.height, s.terms).ok()?);
    }
    let images =
        || result.components.iter().enumerate().flat_map(|(c, k)| k.images.iter().map(move |x| (c, x)));
    Some(Recon {
        cameras,
        poses: images().map(|(_, x)| (x.image, x.pose)).collect(),
        component_of: images().map(|(c, x)| (x.image, c)).collect(),
        references: result.components.iter().map(|k| k.reference).collect(),
        points: BTreeMap::new(),
        principal: images()
            .filter(|(_, x)| x.principal != [0.0, 0.0])
            .map(|(_, x)| (x.image, nalgebra::Vector2::new(x.principal[0], x.principal[1])))
            .collect(),
        focal: images().filter(|(_, x)| x.focal != 0.0).map(|(_, x)| (x.image, x.focal)).collect(),
    })
}

/// One round of the end sequence: `None` when another round follows.
/// One round of the end sequence, or with `steps` the part of it up to that many attempted
/// steps of its solve: `None` when the work goes on (`w.cut` set when the solve was cut, else
/// the next round), else the group's end. An error only for a stored cut that does not fit.
fn round(
    ctx: &Ctx<'_>,
    w: &mut Work,
    steps: Option<usize>,
) -> Result<Option<(GroupResult, ChainStatus)>, String> {
    let p = ctx.params;
    let round = w.round;
    let (before, mut solved, resume) = match w.cut.take() {
        Some(cut) => {
            let (before, solved, state) = cut.resume(ctx, &w.recon)?;
            (before, solved, Some(state))
        }
        None => match before_solve(ctx, w) {
            Ok(before) => {
                let solved = build(ctx, &w.recon, None, &before.free);
                (before, solved, None)
            }
            Err(end) => return Ok(*end),
        },
    };
    let report = match solve_round(&mut solved.problem, &p.solve, round < p.end_rounds, resume, steps) {
        Ok(Progress::Done(r) | Progress::Flat(r)) => r,
        Ok(Progress::Paused(state)) => {
            w.cut = Some(Box::new(SolveCut::new(before, &solved, *state)));
            return Ok(None);
        }
        Err(e) => return Ok(w.fail(ctx, format!("adjustment_failed: {e}"), ChainStatus::Stalled)),
    };
    Ok(after_solve(ctx, w, before, solved, report))
}

/// The work of a round before its solve: the filter, the splits, the valid regions and the
/// observability test. `Err` with the round's end where it ends the round.
fn before_solve(ctx: &Ctx<'_>, w: &mut Work) -> Result<Before, Box<Option<(GroupResult, ChainStatus)>>> {
    let p = ctx.params;
    let round = w.round;
    if round == 0 || round > p.end_rounds {
        return Err(Box::new(w.fail(ctx, "no_checked_solve".into(), ChainStatus::Stalled)));
    }
    // The valid regions again, before anything of the round reads a calibration: the stored
    // state of a chain holds the terms alone, so a round of a chain reads them so, and the
    // group adjusted in one call has to read them the same way. They were computed after the
    // filter, which judged the points of the round after a region update by the region the
    // solve had held: the one-call path and the chain then gave other results under a robust
    // loss (pxc-zxvj, the three-image scene of `region_edge_is_a_region_update`).
    if let Err(e) = regions_again(ctx, &mut w.recon) {
        return Err(Box::new(w.fail(
            ctx,
            format!("calibration_has_no_valid_region: {e}"),
            ChainStatus::Stalled,
        )));
    }
    // The review mode holds the one calibration it chose ([`crate::merge::hold_calibration`]).
    let candidates: BTreeMap<usize, Vec<FrameTerm>> = w
        .recon
        .cameras
        .keys()
        .map(|&s| (s, if p.global_adjustment { ctx.saved_free(s) } else { vec![] }))
        .collect();
    // The observations that passed the check of the round before (none after a round that ended
    // at a region edge, which checks nothing, and none in the first round): the check after this
    // round's solve rejects them by the normalised outlier limit only beyond its band
    // ([`crate::Params::outlier_band`]). The filter before the solve judges every observation
    // at the limit itself, and from round [`crate::Params::rejections_final_from`] what it removes
    // stays out (below): an observation that the solve moved just over the limit leaves once.
    let checked_before = w.solves.last().is_some_and(|r| r.stop != stop_name(StopReason::RegionEdge));
    let mut passed: Vec<(u32, u32)> = w
        .recon
        .points
        .iter()
        .filter(|(_, pt)| pt.on && checked_before)
        .flat_map(|(k, pt)| pt.active.iter().map(move |&i| (k.0, i)))
        .collect();
    passed.par_sort_unstable();
    let points = point_loss(ctx, &w.recon);
    retriangulate(ctx, &mut w.recon, &points, &w.kept_out);
    let (rejected_before, left) = filter(ctx, &mut w.recon, &mut w.not_oriented, &points);
    // What the filter before the solve removes stays out like what the check after it rejects
    // (from round [`crate::Params::rejections_final_from`], under a robust loss from round 1):
    // judged again each round, observations at the limit went and came back, about 24,000 of 8.9
    // million a round on fullframe-2047, and the solve that they moved put others over the
    // limit, round after round (pxc-k5j0).
    if p.solve.loss != LossKind::LeastSquares || round >= p.rejections_final_from {
        w.kept_out.extend(left);
    }
    // A component whose connecting observations were all filtered out is split before the
    // solve: each part gets its own gauge, so no part is solved with a free similarity.
    for c in members(&w.recon).into_keys() {
        if parts_of(ctx, &w.recon, c).len() > 1 {
            let state = w.recon.clone();
            split(ctx, &mut w.recon, &state, c, &mut w.not_oriented);
        }
    }
    if w.recon.poses.is_empty() {
        return Err(Box::new(w.fail(ctx, "no_component_left".into(), ChainStatus::Stalled)));
    }
    let probe = build(ctx, &w.recon, None, &candidates);
    let (held, _) = observe(ctx, &probe);
    let mut free = candidates.clone();
    match &held {
        Some(h) => {
            for (s, list) in h {
                if let Some(v) = free.get_mut(s) {
                    v.retain(|t| !list.iter().any(|(x, _)| x == t));
                }
            }
        }
        None => free.values_mut().for_each(Vec::clear),
    }
    Ok(Before { candidates, free, held, passed, rejected_before, cuts: 0 })
}

/// The work of a round after its solve: the checks, then the next round or the group's end.
fn after_solve(
    ctx: &Ctx<'_>,
    w: &mut Work,
    before: Before,
    solved: Built,
    report: SolveReport,
) -> Option<(GroupResult, ChainStatus)> {
    let p = ctx.params;
    let round = w.round;
    let Before { candidates, free, held, passed, rejected_before, cuts } = before;
    let established = held.is_some();
    let earlier = w.solves.iter().any(|r| r.rejected_before + r.rejected_normalised + r.rejected_cap > 0);
    let robust = report.loss.kind != LossKind::LeastSquares;
    let keep_out = robust || round >= p.rejections_final_from;
    let image_points = solved.problem.observations.len() as u64;
    w.solves.push(SolveRecord {
        round: round as u32,
        stop: stop_name(report.stop).into(),
        iterations: report.iterations as u64,
        accepted: report.accepted as u64,
        start_cost: report.start_cost,
        final_cost: report.final_cost,
        variance_factor: variance_factor(&solved.problem, report.final_squares),
        variance_approximate: robust || earlier || rejected_before > 0,
        loss: report.loss.kind.name().into(),
        loss_scale: robust.then_some(report.loss.c),
        image_points,
        image_points_mean_square: if image_points > 0 {
            report.final_squares / image_points as f64
        } else {
            0.0
        },
        rejected_before,
        rejected_normalised: 0,
        rejected_cap: 0,
        reduced: report.reduced.name().into(),
        inner_solves: report.inner.solves as u64,
        inner_iterations: report.inner.iterations as u64,
        inner_limited: report.inner.limited as u64,
        inner_failed: report.inner.failed as u64,
        cuts,
    });
    // A solve held at the edge of the valid region it used is the region update of the end
    // sequence (sparse §5.1 "Life cycle"): its last accepted values keep every observation
    // inside the region, and the next round computes the regions again from them and solves
    // again. Nothing of this solve is published.
    if report.stop == StopReason::RegionEdge && round < p.end_rounds {
        crate::model::write_back(&mut w.recon, &solved);
        w.round += 1;
        return None;
    }
    // A flat solve (its cost no longer moves while its steps are not small; never in the last
    // round) is checked like a converged one, and the next round always follows: the
    // observations that the check rejects, or a part that fails a hard check, may be what held
    // it (fullframe-2047 round 3: 150 steps of 1e-10 of the cost each to the iteration limit;
    // the 45,028 observations rejected after it held it, and the next round converged in 41,
    // pxc-61ta). With nothing to remove the next round solves on from the same values.
    // So is a solve that reached the iteration limit in a round before the last: its last
    // accepted values are kept and the next round solves on from them (fullframe-2047, a trial of
    // pxc-k5j0: round 7 took 200 steps, the cost still falling by 7e-6 of itself a step between
    // refused steps at the edge of the valid region, and failed the whole group of 2,038 images).
    let flat_solve =
        report.stop == StopReason::Flat || (report.stop == StopReason::MaxIterations && round < p.end_rounds);
    if report.stop != StopReason::Converged && !flat_solve {
        let reason = format!("component_not_converged: {}", stop_name(report.stop));
        return w.fail(ctx, reason, chain_status(report.stop));
    }
    crate::model::write_back(&mut w.recon, &solved);
    // The published regions, from the adjusted calibration.
    if let Err(e) = regions_again(ctx, &mut w.recon) {
        return w.fail(ctx, format!("calibration_has_no_valid_region: {e}"), ChainStatus::Stalled);
    }
    let after = build(ctx, &w.recon, None, &candidates);
    let by_limit = outliers_by_limit_held(ctx, &after, &|k| passed.binary_search(k).is_ok());
    drop(passed);
    if let Some(last) = w.solves.last_mut() {
        last.rejected_normalised = by_limit.normalised;
        last.rejected_cap = by_limit.cap;
    }
    let by_limit_keys: BTreeSet<(u32, u32)> = by_limit.keys.iter().copied().collect();
    let mut rejected = by_limit.keys;
    let mut support = w.recon.clone();
    reject(&mut support, &rejected);
    // The point rules on the support set: a point that the rejected observations left with rays
    // too close to fix its depth leaves the set with its other observations (pxc-74rl).
    let touched: BTreeSet<PointKey> = rejected.iter().map(|(t, i)| w.recon.key_of(*t, *i)).collect();
    let flat: Vec<(u32, u32)> = support
        .below_angle(ctx, &touched)
        .into_iter()
        .filter_map(|k| support.points.get(&k).map(|p| (k, p)))
        .flat_map(|(k, p)| p.active.iter().map(move |&i| (k.0, i)).collect::<Vec<_>>())
        .collect();
    reject(&mut support, &flat);
    rejected.extend(flat);
    support.prune_short(ctx.params.min_track_length);
    // The images that their own verified pairs refute leave before the other checks, which would
    // blame the component for them, and the rest is solved again. Asked after the solve, not
    // before it: a merged state can start some pixels off, and the solve sets that right.
    let refuted = support.refuted_groups(ctx, None);
    if !refuted.is_empty() {
        if round == p.end_rounds {
            let what: Vec<String> = refuted
                .iter()
                .map(|g| format!("images {:?}: {} of {} pairs", g.images, g.against, g.asked))
                .collect();
            let reason = format!("hard_check_failed: refuted_by_pairs: {}", what.join("; "));
            return w.fail(ctx, reason, ChainStatus::Stalled);
        }
        reject(&mut w.recon, &rejected);
        if keep_out {
            w.kept_out.extend(rejected.iter().copied());
        }
        leave_refuted(ctx, &mut w.recon, refuted, &mut w.not_oriented);
        w.round += 1;
        return None;
    }
    // The hard checks per component.
    // The failed components, each with its reason and the parts it splits into (empty: none).
    let mut failed: Vec<(usize, String, Vec<BTreeSet<u32>>)> = Vec::new();
    for &c in members(&support).keys() {
        if let Err(e) = hard_checks(ctx, &support, c) {
            failed.push((c, e, Vec::new()));
        }
    }
    let mut ratios = BTreeMap::new();
    // The observability test after the solve, when it ran on the system of the rank check.
    let mut observed = None;
    // That system, for the covariance of a publication.
    let mut system = None;
    if failed.is_empty() {
        let built = build(ctx, &support, None, &free);
        // A support set that is the state the solve left (nothing rejected, no term held) is
        // the problem of the observability test after the solve: the two checks and the
        // covariance share its system, formed once (pxc-tbbb). The test runs first, so that
        // its factor of the camera block and the factor of the whole system are not held at
        // once; their order changes no result.
        if built.problem == after.problem {
            system = CheckSystem::new(&after.problem, &ctx.params.checks).ok();
            observed = Some(observe_with(ctx, &after, system.as_ref()));
        }
        match group_rank(ctx, &support, (&built, system.as_ref())) {
            Ok(r) => ratios = members(&support).keys().map(|&c| (c, r.clone())).collect(),
            // Points that the support set does not determine fail the point rules counted
            // with the observations that pass the final checks: with a round left their
            // observations leave like rejected ones and the set is not settled, so the next
            // round solves without them (fullframe-2047: 2 such points of 2.2M dropped a
            // component of 1,511 images, pxc-74rl). On the last round their components fail.
            Err(RankFail::Points(keys, _)) if round < p.end_rounds => {
                for k in &keys {
                    if let Some(point) = support.points.get(k) {
                        rejected.extend(point.active.iter().map(|&i| (k.0, i)));
                    }
                }
            }
            Err(RankFail::Points(keys, e)) => {
                let blamed: BTreeSet<usize> = keys.iter().map(|k| k.1).collect();
                failed.extend(blamed.into_iter().map(|c| (c, e.clone(), Vec::new())));
            }
            Err(RankFail::Components(blamed, e)) => {
                failed.extend(blamed.into_iter().map(|(c, parts)| (c, e.clone(), parts)));
            }
        }
    }
    if !failed.is_empty() {
        if round == p.end_rounds {
            let what: Vec<String> = failed.iter().map(|(c, e, _)| format!("component {c}: {e}")).collect();
            return w.fail(ctx, format!("hard_check_failed: {}", what.join("; ")), ChainStatus::Stalled);
        }
        reject(&mut w.recon, &rejected);
        if keep_out {
            w.kept_out.extend(rejected.iter().copied());
        }
        for (c, e, parts) in failed {
            let images: Vec<u32> =
                w.recon.component_of.iter().filter(|(_, k)| **k == c).map(|(i, _)| *i).collect();
            let kept = images.iter().any(|i| ctx.held(*i));
            if e == "component_separates" {
                split(ctx, &mut w.recon, &support, c, &mut w.not_oriented);
            } else if !parts.is_empty() {
                // The null directions of the component's own system move rigid parts against
                // each other: each part goes on as a component of its own, and the next round
                // checks them again (pxc-62b2).
                split_into(&mut w.recon, c, parts, &format!("hard_check_failed: {e}"), &mut w.not_oriented);
            } else if kept && images.iter().any(|i| !ctx.held(*i)) {
                // A kept camera is never dropped for a check of the joint system: this run's
                // images of the component leave it.
                for i in images.into_iter().filter(|i| !ctx.held(*i)) {
                    w.recon.remove_image(i);
                    w.not_oriented.insert(i, format!("hard_check_failed: {e}"));
                }
                w.recon.prune_points();
            } else {
                drop_component(&mut w.recon, c, &format!("hard_check_failed: {e}"), &mut w.not_oriented);
            }
        }
        w.round += 1;
        return None;
    }
    // The observability test after the solve decides only whether a set with nothing rejected
    // settled, and is published: a round that rejects (or whose solve was flat) and is not the
    // last needs neither, and skips it (pxc-tbbb: 0.8 s of each of the first four rounds of
    // gopro-415's end sequence).
    let (held_after, obs_after) = match observed {
        Some(o) => o,
        None if (rejected.is_empty() && !flat_solve) || round == p.end_rounds => observe(ctx, &after),
        None => (None, None),
    };
    let held_now: Held = held.clone().unwrap_or_default();
    let settled = rejected.is_empty() && held_after.as_ref() == held.as_ref() && !flat_solve;
    if settled || round == p.end_rounds {
        let last = Checked {
            solved,
            loss: report.loss,
            outliers: by_limit_keys,
            after,
            held: held_now,
            free,
            settled: settled && established,
            observability: obs_after,
            ratios,
            system,
        };
        let not_oriented = std::mem::take(&mut w.not_oriented);
        let mut result = publish(ctx, &w.recon, last, not_oriented, std::mem::take(&mut w.solves));
        result.scoped_failure = w.fallback.take();
        let status = match (&result.failure, settled) {
            (Some(_), _) => ChainStatus::Stalled,
            (None, true) => ChainStatus::Converged,
            (None, false) => ChainStatus::MaximumLength,
        };
        return Some((result, status));
    }
    reject(&mut w.recon, &rejected);
    if keep_out {
        w.kept_out.extend(rejected.iter().copied());
    }
    w.recon.prune_short(ctx.params.min_track_length);
    w.round += 1;
    None
}

/// The kept-base check of the kept cameras of a component (plans/fv/sparse.md §5.5 "Kept-base
/// check"): of each kept camera's base support observations on changed tracks that the input
/// still holds, those not in the support set (`support`, keyed by track and image).
fn kept_check<T>(ctx: &Ctx<'_>, images: &BTreeSet<u32>, support: &BTreeMap<(u32, u32), T>) -> Vec<KeptCheck> {
    let p = ctx.params;
    let mut out = Vec::new();
    for &i in images.iter().filter(|i| ctx.held(**i)) {
        let Some(tracks) = ctx.hold.base_support.get(&i) else { continue };
        let held: Vec<u32> = tracks
            .iter()
            .copied()
            .filter(|t| ctx.track_index.get(t).is_some_and(|&ti| ctx.track_obs[ti].contains_key(&i)))
            .collect();
        if held.len() < p.kept_base_min_observations.max(1) {
            continue;
        }
        let failing = held.iter().filter(|t| !support.contains_key(&(**t, i))).count();
        out.push(KeptCheck {
            image: i,
            checked: held.len() as u32,
            failing: failing as u32,
            disagrees: failing as f64 > p.kept_base_failing_share * held.len() as f64,
        });
    }
    out
}

/// Each calibration copy again from its terms at the sensor's image size: its valid region.
pub(crate) fn regions_again(ctx: &Ctx<'_>, recon: &mut Recon) -> Result<(), String> {
    for (&s, cam) in recon.cameras.iter_mut() {
        let sensor = &ctx.input.sensors[s];
        *cam = Camera::new(sensor.model, sensor.width, sensor.height, *cam.terms())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The last checked solve of the end sequence, with what publication needs from it.
struct Checked {
    solved: Built,
    /// The loss of the last solve, with its scale.
    loss: Loss,
    /// The observations of `after` that the outlier limits of its check rejected.
    outliers: BTreeSet<(u32, u32)>,
    /// The problem at the adjusted values with the saved-free terms (the final checks).
    after: Built,
    held: Held,
    free: BTreeMap<usize, Vec<FrameTerm>>,
    settled: bool,
    observability: Option<Observability>,
    /// The rank ratio of each component, with the record of the check's method.
    ratios: BTreeMap<usize, (f64, String)>,
    /// The check system of `after`'s problem, when the checks after the solve shared one.
    system: Option<CheckSystem>,
}

/// Splits a separated component into its connected parts, each with its own gauge.
fn split(
    ctx: &Ctx<'_>,
    recon: &mut Recon,
    support: &Recon,
    comp: usize,
    not_oriented: &mut BTreeMap<u32, String>,
) {
    let parts = parts_of(ctx, support, comp);
    split_into(recon, comp, parts, "separated_in_end_sequence", not_oriented);
}

/// Splits component `comp` into `parts` (its images, in the order of their smallest image): the
/// first keeps the component, each other part of two or more images becomes a component of its
/// own, and the images of a part of one leave with `alone` as their reason.
fn split_into(
    recon: &mut Recon,
    comp: usize,
    parts: Vec<BTreeSet<u32>>,
    alone: &str,
    not_oriented: &mut BTreeMap<u32, String>,
) {
    for (k, part) in parts.into_iter().enumerate() {
        if part.len() < 2 {
            for i in part {
                recon.remove_image(i);
                not_oriented.insert(i, alone.into());
            }
            continue;
        }
        if k == 0 {
            if let Some(first) = part.first() {
                recon.references[comp] = *first;
            }
            continue;
        }
        let new = recon.references.len();
        if let Some(first) = part.first() {
            recon.references.push(*first);
        }
        for &i in &part {
            recon.component_of.insert(i, new);
        }
        // The points follow their images: the observations of the new component leave the
        // points of the old one for points of their own, at the same place.
        let keys: Vec<u32> = recon.points.keys().filter(|k| k.1 == comp).map(|k| k.0).collect();
        for track in keys {
            let Some(p) = recon.points.get_mut(&(track, comp)) else { continue };
            let moved: BTreeSet<u32> = p.active.iter().copied().filter(|i| part.contains(i)).collect();
            if moved.is_empty() {
                continue;
            }
            p.active.retain(|i| !moved.contains(i));
            let (x, on) = (p.x, p.on);
            recon.points.insert((track, new), Point { x, active: moved, on });
        }
    }
    recon.prune_points();
}

/// The covariance of the published component with these images, from the covariances of the
/// last solve (its components numbered by the problem).
fn component_covariance(
    solved: &Built,
    all: &Result<Vec<parallaxcraft_ba::analysis::ComponentCovariance>, String>,
    images: &BTreeSet<u32>,
    sigma0: Option<f64>,
) -> Result<CameraCovariance, String> {
    let all = all.as_ref().map_err(Clone::clone)?;
    let found = all
        .iter()
        .find(|c| c.poses.iter().any(|(j, _)| solved.images.get(*j).is_some_and(|i| images.contains(i))));
    let c = found.ok_or("no solved camera of the component")?;
    let image = |j: usize| solved.images.get(j).copied();
    let (datum, reference, scale_image, reason) = match &c.datum {
        CovarianceDatum::InnerMinimumTrace => ("inner_minimum_trace", None, None, None),
        CovarianceDatum::FixedCamera { reference, scale, reason } => {
            ("fixed_camera", image(*reference), scale.and_then(image), Some(reason.clone()))
        }
    };
    let k = sigma0.unwrap_or(1.0);
    Ok(CameraCovariance {
        datum: datum.into(),
        reference,
        scale_image,
        reason,
        datum_ratio: c.datum_ratio,
        scaled: sigma0.is_some(),
        poses: c
            .poses
            .iter()
            // The matrix is symmetric: its column-major storage is also row-major.
            .filter_map(|(j, m)| Some((image(*j)?, m.iter().map(|v| v * k).collect::<Vec<f64>>())))
            .collect(),
    })
}

fn residual_numbers(errors: &mut [(f64, f64)]) -> Residuals {
    if errors.is_empty() {
        return Residuals::default();
    }
    let n = errors.len();
    let index = |q: f64| ((q * (n - 1) as f64).round() as usize).min(n - 1);
    let mut normalised: Vec<f64> = errors.iter().map(|e| e.1).collect();
    normalised.sort_by(f64::total_cmp);
    errors.sort_by(|a, b| a.0.total_cmp(&b.0));
    let at = |q: f64| errors[index(q)].0;
    let rms = (errors.iter().map(|e| e.0 * e.0).sum::<f64>() / n as f64).sqrt();
    let rmsn = (errors.iter().map(|e| e.1 * e.1).sum::<f64>() / n as f64).sqrt();
    Residuals {
        count: n as u64,
        rms_px: rms,
        mean_px: errors.iter().map(|e| e.0).sum::<f64>() / n as f64,
        p50_px: at(0.5),
        p90_px: at(0.9),
        p95_px: at(0.95),
        max_px: errors[n - 1].0,
        rms_normalised: rmsn,
        max_normalised: errors.iter().map(|e| e.1).fold(0.0, f64::max),
        p50_normalised: normalised[index(0.5)],
        p90_normalised: normalised[index(0.9)],
        p95_normalised: normalised[index(0.95)],
    }
}

/// The errors of the support observations of a tie point: image, pixels, divided by the feature
/// scale.
type SupportErrors = Vec<(u32, f64, f64)>;

/// What a published tie point is judged on: the residual of each observation that passes the
/// final checks (pixels, divided by the feature scale, the vector), the observations of the last
/// solve, and the built problem of the checks with the place of each observation in it.
struct Support<'a> {
    per_obs: &'a BTreeMap<(u32, u32), (f64, f64, nalgebra::Vector2<f64>)>,
    solved: &'a BTreeSet<(u32, u32)>,
    after: &'a Built,
    after_index: &'a BTreeMap<(u32, u32), usize>,
}

/// The published tie point of the point `key` of `recon` in the component of images `imgs`:
/// its support (its active observations that pass the final checks), `None` below the track
/// length; with the errors of its support observations (image, pixels, divided by the feature
/// scale).
fn tie_point(
    ctx: &Ctx<'_>,
    recon: &Recon,
    key: PointKey,
    p: &Point,
    imgs: &BTreeSet<u32>,
    s: &Support<'_>,
) -> Option<(TiePoint, SupportErrors)> {
    let (id, c) = key;
    let support: Vec<u32> = p.active.iter().copied().filter(|i| s.per_obs.contains_key(&(id, *i))).collect();
    if support.len() < ctx.params.min_track_length.max(2) {
        return None;
    }
    let solved_imgs: Vec<u32> = p.active.iter().copied().filter(|i| s.solved.contains(&(id, *i))).collect();
    let ti = ctx.track_index.get(&id).copied().unwrap_or(0);
    let mut max_px = 0.0f64;
    let mut max_n = 0.0f64;
    let mut scales = 0.0;
    let mut errors = Vec::with_capacity(support.len());
    for i in &support {
        let (e, en, _) = s.per_obs[&(id, *i)];
        max_px = max_px.max(e);
        max_n = max_n.max(en);
        scales += ctx.feature_scale(ti, *i);
        errors.push((*i, e, en));
    }
    // The angle over the support only (`support` is in `active` order).
    let angle = recon.angle_over(ctx, (id, c), &support).unwrap_or(0.0).to_degrees();
    let indices: Option<Vec<usize>> = support.iter().map(|i| s.after_index.get(&(id, *i)).copied()).collect();
    let ratio = indices.and_then(|ks| {
        let point = s.after.problem.observations.get(*ks.first()?)?.point;
        point_uncertainty(&s.after.problem, point, ks, ctx.params.uncertainty_ratio_cap)
    });
    let location = |i: u32| ctx.track_obs[ti].get(&i).map_or(0, |&o| ctx.input.tracks[ti].obs[o].location);
    let others = ctx.input.tracks[ti]
        .obs
        .iter()
        .filter(|o| !support.contains(&o.image))
        .map(|o| (o.image, o.location, imgs.contains(&o.image)))
        .collect();
    let added: Vec<(u32, [f64; 2])> = ctx.track_obs[ti]
        .iter()
        .filter(|(i, _)| support.contains(i))
        .map(|(i, &oi)| (*i, ctx.input.tracks[ti].obs[oi]))
        .filter(|(_, o)| o.added)
        .map(|(i, o)| (i, o.pixel))
        .collect();
    let point = TiePoint {
        added,
        track: id,
        x: [p.x.x, p.x.y, p.x.z],
        max_error_px: max_px,
        max_error_normalised: max_n,
        angle_deg: angle,
        mean_scale: scales / support.len() as f64,
        uncertainty_ratio: ratio.map(|r| r.value),
        uncertainty_capped: ratio.is_some_and(|r| r.capped),
        locations: support.iter().map(|&i| location(i)).collect(),
        others,
        support,
        solved: solved_imgs,
    };
    Some((point, errors))
}

fn publish(
    ctx: &Ctx<'_>,
    recon: &Recon,
    last: Checked,
    not_oriented: BTreeMap<u32, String>,
    solves: Vec<SolveRecord>,
) -> GroupResult {
    let Checked {
        solved,
        loss,
        outliers: rejected,
        after,
        held,
        free,
        settled,
        observability: obs_after,
        ratios,
        system,
    } = last;
    // σ0² of the last solve, when available: the covariances are scaled by it.
    let sigma0 = solves.last().and_then(|r| r.variance_factor).map(|v| v.0).filter(|v| v.is_finite());
    // The covariance of the solved problem: on the shared system when that is its problem (the
    // values the solve left, the same free terms), whose factor the rank check formed.
    let covariances = match system.filter(|_| solved.problem == after.problem) {
        Some(s) => s.camera_covariance(&solved.problem, &loss, &ctx.params.checks),
        None => camera_covariance(&solved.problem, &loss, &ctx.params.checks),
    };
    let (solved, after, held, free, ratios) = (&solved, &after, &held, &free, &ratios);
    // Support set: the observations of `after` that pass the final checks.
    // On the threads of the task, then built at once (pxc-k8k1): the keys are those of distinct
    // observations, so the map is the one of inserting them in order.
    let res = residuals(&after.problem);
    let per_obs: BTreeMap<(u32, u32), (f64, f64, nalgebra::Vector2<f64>)> = after
        .keys
        .par_iter()
        .zip(res.par_iter())
        .filter(|(key, _)| !rejected.contains(*key))
        .filter_map(|(key, r)| {
            let r = (*r)?;
            let ti = ctx.track_index.get(&key.0).copied().unwrap_or(0);
            let scale = ctx.feature_scale(ti, key.1);
            Some((*key, (r.norm(), r.norm() / scale, r)))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect();
    let solved_keys: BTreeSet<(u32, u32)> = solved.keys.iter().copied().collect();
    // The observation of each key in `after`, for the uncertainty ratio over the support.
    let after_index: BTreeMap<(u32, u32), usize> =
        after.keys.iter().enumerate().map(|(k, key)| (*key, k)).collect();
    let judged = Support { per_obs: &per_obs, solved: &solved_keys, after, after_index: &after_index };
    let mut components = Vec::new();
    for (c, imgs) in members(recon) {
        let mut points = Vec::new();
        let mut errors = Vec::new();
        let mut per_image: BTreeMap<u32, Vec<(f64, f64)>> = BTreeMap::new();
        // Each tie point on its own on the threads of the task (pxc-k8k1: 1.6 s on one core at
        // gopro-415), gathered in point order.
        let found: Vec<(TiePoint, SupportErrors)> = recon
            .points
            .par_iter()
            .filter(|((_, of), p)| *of == c && p.on && p.active.iter().any(|i| imgs.contains(i)))
            .filter_map(|(&(id, _), p)| tie_point(ctx, recon, (id, c), p, &imgs, &judged))
            .collect();
        for (point, errs) in found {
            for (i, e, en) in errs {
                errors.push((e, en));
                per_image.entry(i).or_default().push((e, en));
            }
            points.push(point);
        }
        let reference = recon.references.get(c).copied().unwrap_or(0);
        let scale_image = imgs.iter().copied().filter(|i| *i != reference).max_by(|a, b| {
            let d = |i: &u32| (recon.poses[i].centre() - recon.poses[&reference].centre()).norm();
            d(a).total_cmp(&d(b)).then(b.cmp(a))
        });
        components.push(ComponentResult {
            reference,
            scale_image,
            images: imgs
                .iter()
                .map(|i| ImagePose {
                    image: *i,
                    pose: recon.poses[i],
                    principal: recon.principal.get(i).map_or([0.0, 0.0], |d| [d.x, d.y]),
                    focal: recon.focal.get(i).copied().unwrap_or(0.0),
                })
                .collect(),
            points,
            settled,
            residuals: residual_numbers(&mut errors),
            per_image: per_image
                .into_iter()
                .map(|(image, mut e)| ImageReview {
                    image,
                    tie_points: e.len() as u64,
                    residuals: residual_numbers(&mut e),
                })
                .collect(),
            rank_ratio: ratios.get(&c).map_or(0.0, |r| r.0),
            rank_method: ratios.get(&c).map(|r| r.1.clone()).unwrap_or_default(),
            covariance: component_covariance(solved, &covariances, &imgs, sigma0),
            kept_check: kept_check(ctx, &imgs, &per_obs),
        });
    }
    // Sensors.
    let (precision, position) = match &obs_after {
        Some(Observability::Established { precision, position_sigma_px, .. }) => {
            (Some(precision), Some(*position_sigma_px))
        }
        _ => (None, None),
    };
    let mut sensors = Vec::new();
    for (k, &s) in after.sensors.iter().enumerate() {
        let cam = &recon.cameras[&s];
        let obs = sensor_obs(ctx, s, &per_obs);
        let saved = ctx.input.sensors[s].states;
        let effective: Vec<(FrameTerm, EffectiveTermState)> = FrameTerm::ALL
            .iter()
            .map(|&t| {
                let e = match saved.get(t) {
                    TermState::FixedByUser => EffectiveTermState::FixedByUser,
                    TermState::FixedByDefault => EffectiveTermState::FixedByDefault,
                    _ if free.get(&s).is_some_and(|v| v.contains(&t)) => EffectiveTermState::Estimated,
                    _ if held.get(&s).is_some_and(|v| v.iter().any(|(x, _)| *x == t)) => {
                        EffectiveTermState::HeldNotObservable
                    }
                    _ => EffectiveTermState::NotAdjustedObservabilityNotEstablished,
                };
                (t, e)
            })
            .collect();
        let mut sigma = Vec::new();
        let mut correlation = Vec::new();
        if let Some(pr) = precision {
            let idx: Vec<usize> = (0..pr.terms.len()).filter(|&a| pr.terms[a].sensor == k).collect();
            for &a in &idx {
                sigma.push((pr.terms[a].term, pr.sigma[a]));
                for &b in &idx {
                    correlation.push(pr.correlation[a * pr.terms.len() + b]);
                }
            }
        }
        sensors.push(SensorResult {
            sensor: s,
            terms: *cam.terms(),
            valid_radius: cam.valid_radius(),
            covers_image: cam.covers_image(),
            saved,
            effective,
            sigma,
            correlation,
            position_sigma_px: position,
            residual_grid: grid(ctx, s, &obs),
            radial: radial(ctx, s, cam.terms(), &obs),
        });
    }
    GroupResult { failure: None, components, sensors, not_oriented, solves, scoped_failure: None }
}

/// The support observations of `sensor` with their pixel, residual and weight (1 / feature
/// scale), in the order of `per_obs`: the inputs of [`radial`] and [`grid`], looked up on the
/// threads of the task (pxc-k8k1); the sums over them stay in this order.
type SensorObs = Vec<(nalgebra::Vector2<f64>, nalgebra::Vector2<f64>, f64)>;

fn sensor_obs(
    ctx: &Ctx<'_>,
    sensor: usize,
    per_obs: &BTreeMap<(u32, u32), (f64, f64, nalgebra::Vector2<f64>)>,
) -> SensorObs {
    per_obs
        .par_iter()
        .filter_map(|((track, image), (_, _, r))| {
            if ctx.image_sensor.get(image) != Some(&sensor) {
                return None;
            }
            let ti = *ctx.track_index.get(track)?;
            let px = ctx.pixel(ti, *image)?;
            Some((px, *r, 1.0 / ctx.feature_scale(ti, *image)))
        })
        .collect()
}

/// The radial profile of the support observations of a sensor ([`sensor_obs`]) about the
/// principal point of its published terms.
fn radial(ctx: &Ctx<'_>, sensor: usize, terms: &FrameTerms, obs: &SensorObs) -> RadialProfile {
    let s = &ctx.input.sensors[sensor];
    let pp = nalgebra::Vector2::new(
        f64::from(s.width) / 2.0 - 0.5 + terms.cx,
        f64::from(s.height) / 2.0 - 0.5 + terms.cy,
    );
    radial_profile(s.width, s.height, pp, obs.iter().copied())
}

fn grid(ctx: &Ctx<'_>, sensor: usize, obs: &SensorObs) -> ResidualGrid {
    let s = &ctx.input.sensors[sensor];
    let (w, h) = (f64::from(s.width), f64::from(s.height));
    let columns = (100.0 * w / (w + h)).ceil().max(1.0) as u32;
    let rows = (100.0 * h / (w + h)).ceil().max(1.0) as u32;
    let mut acc = vec![[0.0f64; 4]; (columns * rows) as usize];
    for &(px, r, wgt) in obs {
        let cx = (((px.x + 0.5) / w) * f64::from(columns)).floor().clamp(0.0, f64::from(columns - 1)) as u32;
        let cy = (((px.y + 0.5) / h) * f64::from(rows)).floor().clamp(0.0, f64::from(rows - 1)) as u32;
        let cell = &mut acc[(cy * columns + cx) as usize];
        cell[0] += r.x * wgt;
        cell[1] += r.y * wgt;
        cell[2] += wgt;
        cell[3] += 1.0;
    }
    let cells = acc
        .into_iter()
        .map(|c| if c[2] > 0.0 { [c[0] / c[2], c[1] / c[2], c[3]] } else { [0.0, 0.0, 0.0] })
        .collect();
    ResidualGrid { columns, rows, cells }
}

#[cfg(test)]
mod tests {
    use super::rigid_parts;

    /// Two parts that share two points are two parts (the rotation about the line through the
    /// points is free); with a third shared point they are one, also when no two images share
    /// three points (the link is counted between parts, not image pairs).
    #[test]
    fn parts_join_on_three_shared_points() {
        let images: Vec<u32> = (0..6).collect();
        // Images 0-2 and 3-5, each part well joined inside.
        let inside: Vec<Vec<u32>> = (0..4).flat_map(|_| [vec![0, 1, 2], vec![3, 4, 5]]).collect();
        let two = [inside.clone(), vec![vec![0, 3], vec![1, 4]]].concat();
        let parts = rigid_parts(&images, &two, &[]);
        assert_eq!(parts.len(), 2, "{parts:?}");
        let three = [inside, vec![vec![0, 3], vec![1, 4], vec![2, 5]]].concat();
        assert_eq!(rigid_parts(&images, &three, &[]).len(), 1);
        // A kept group is one part whatever its points.
        assert_eq!(rigid_parts(&images, &two, &[vec![2, 3]]).len(), 1);
    }
}
