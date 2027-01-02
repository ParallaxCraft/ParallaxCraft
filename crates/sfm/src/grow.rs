//! The incremental engine for one component of the view graph (plans/fv/sparse.md §5.5
//! "Incremental engine rules"): the start pair tested by a block of three cameras on a copy,
//! then growth in batches by absolute pose, new points, local and global adjustments, and
//! retries when the inputs of a waiting image change; when growth ends, a new start on the
//! images that it did not reach ("Components"). Sources: Snavely et al. 2006; Schönberger and
//! Frahm 2016 (the order of steps); the rules are the plan's. The order of the start
//! candidates by a growth forecast on the track graph is our own (`forecast`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use parallaxcraft_ba::analysis::{Observability, observability};
use parallaxcraft_ba::{Loss, StopReason, lm};
use parallaxcraft_camera::{Camera, Region, RegionEnd};
use parallaxcraft_geometry::absolute::{self, AbsolutePose, AbsolutePoseParams, PoseCorrespondence};
use parallaxcraft_geometry::batch::RayPairs;
use parallaxcraft_geometry::essential;
use parallaxcraft_geometry::observation::{RayObservation, RayPair, skew};
use parallaxcraft_geometry::ransac::{self, Problem};
use parallaxcraft_geometry::sample::{Sampler, mix_seed};
use parallaxcraft_geometry::triangulation::{midpoint, triangulation_angle};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{FrameTerm, FrameTerms};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::input::{PairIn, SensorStart, SupportKind};
use crate::model::{
    Ctx, Point, Recon, build, camera_ray, cell_bit, fingerprint, outliers, pixel_error, reject, scene_ray,
    spread_cells, write_back,
};
use crate::{PoseBits, ReconRecord, pose_bits, pose_from_bits};

/// How the component started.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartInfo {
    pub a: u32,
    pub b: u32,
    pub third: u32,
    /// No candidate met the preferred targets: the best one that met every hard criterion.
    pub weak: bool,
    pub points: usize,
    pub median_angle_deg: f64,
    /// Candidates that were not used, with the reason (deferred ambiguities included).
    pub refused: Vec<String>,
}

/// The reconstruction of one start, with those of the starts before it.
#[derive(Clone, Debug, PartialEq)]
pub struct Reconstruction {
    pub recon: Option<Recon>,
    pub start: Option<StartInfo>,
    /// Each image given to this start that it did not orient, with its reason.
    pub not_oriented: BTreeMap<u32, String>,
    /// The finished reconstructions of the starts before this one, in their order: each start
    /// after the first took the images that the starts before it did not reach (plans/fv/sparse.md
    /// §5.5 "Components"), so no image has a pose in two of them.
    pub earlier: Vec<Reconstruction>,
    /// The base component (index in [`crate::BaseIn::components`]) that a part of a continued
    /// run grew from ([`crate::ReconRecord::base`]); empty for a start.
    pub base: Vec<usize>,
    /// The images that also passed in other base parts ([`crate::ReconRecord::base_links`]).
    pub base_links: Vec<(u32, Vec<usize>)>,
}

impl Reconstruction {
    /// The images given to this start: each has a pose or a reason.
    pub fn images(&self) -> BTreeSet<u32> {
        let posed = self.recon.iter().flat_map(|r| r.poses.keys());
        posed.chain(self.not_oriented.keys()).copied().collect()
    }
}

/// What a later start of a component takes from the starts before it (plans/fv/sparse.md §5.5
/// "Components"): for each sensor, the calibration copy of the start that oriented the most
/// images of the sensor (the earliest of equals), and that count. The later start begins from
/// this copy, not from the start calibration, and its adjustments hold the sensor's terms
/// until it has oriented more images of the sensor than that count: a few images do not
/// estimate a calibration that many images have estimated (three images of phone-28 on their
/// own gave f 2 % off with k1 0.25, and the end sequence then lost them, pxc-gzq). Empty for
/// the first start.
#[derive(Clone, Debug, Default)]
pub struct Prior {
    cameras: BTreeMap<usize, Camera>,
    images: BTreeMap<usize, usize>,
}

impl Prior {
    /// From the starts before, in their order: the terms of each sensor copy, and the oriented
    /// images. A copy with no valid region at the sensor's image size is passed over.
    pub fn of(
        ctx: &Ctx<'_>,
        earlier: impl IntoIterator<Item = (Vec<(usize, FrameTerms)>, Vec<u32>)>,
    ) -> Self {
        let mut prior = Self::default();
        for (sensors, posed) in earlier {
            for (s, terms) in sensors {
                let n = posed.iter().filter(|i| ctx.image_sensor.get(i) == Some(&s)).count();
                let Some(sensor) = ctx.input.sensors.get(s) else { continue };
                if n <= prior.images.get(&s).copied().unwrap_or(0) {
                    continue;
                }
                if let Ok(camera) = Camera::new(sensor.model, sensor.width, sensor.height, terms) {
                    prior.cameras.insert(s, camera);
                    prior.images.insert(s, n);
                }
            }
        }
        prior
    }

    /// The calibration copy that a later start of the sensor begins from, if any.
    pub fn camera(&self, sensor: usize) -> Option<Camera> {
        self.cameras.get(&sensor).copied()
    }

    /// The same from finished reconstructions.
    fn of_reconstructions<'r>(ctx: &Ctx<'_>, earlier: impl IntoIterator<Item = &'r Reconstruction>) -> Self {
        Self::of(
            ctx,
            earlier.into_iter().filter_map(|r| r.recon.as_ref()).map(|r| {
                (r.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(), r.poses.keys().copied().collect())
            }),
        )
    }

    /// The same from their records.
    fn of_records(ctx: &Ctx<'_>, earlier: &[ReconRecord]) -> Self {
        Self::of(ctx, earlier.iter().map(|r| (r.sensors.clone(), r.poses.iter().map(|(i, _)| *i).collect())))
    }
}

/// The free terms of a growth-stage adjustment: f and k1 from the start block, k2 from the
/// stated count of oriented images of the sensor, all saved-free terms at the end of the block
/// (`release`); never a term that is not saved free, and none of a sensor whose calibration
/// comes from a start before with as many or more oriented images ([`Prior`]).
pub fn staged_terms(
    ctx: &Ctx<'_>,
    recon: &Recon,
    release: bool,
    prior: &Prior,
) -> BTreeMap<usize, Vec<FrameTerm>> {
    let mut out = BTreeMap::new();
    for &s in recon.cameras.keys() {
        let oriented = recon.poses.keys().filter(|i| ctx.image_sensor.get(i) == Some(&s)).count();
        let held = prior.images.get(&s).is_some_and(|n| oriented <= *n);
        let terms: Vec<FrameTerm> = ctx
            .saved_free(s)
            .into_iter()
            .filter(|t| {
                !held
                    && (release
                        || matches!(t, FrameTerm::F | FrameTerm::K1)
                        || (*t == FrameTerm::K2 && oriented >= ctx.params.k2_from_images))
            })
            .collect();
        out.insert(s, terms);
    }
    out
}

/// A global adjustment of the state with the given candidate terms, less the terms that the
/// observability test holds. Gives whether it converged; the state changes only then.
///
/// A solve held at the edge of the valid region it used ([`StopReason::RegionEdge`]) is a
/// region update, as in the end sequence (sparse §5.1 "Life cycle"): its last accepted values
/// are taken, the regions are computed again from the adjusted calibration, the observations
/// that have no valid projection in them are rejected (the filter of the end sequence's rounds,
/// sparse §5.5 "End"), and the same terms are solved again, at most
/// [`crate::Params::end_rounds`] solves in all. Only a solve that frees a calibration term can
/// move a region, so with none free the edge is a failed solve. Without that filter one
/// observation outside the new region failed the next solve at its start, and the whole
/// adjustment was undone (fullframe-2047, main part of 1,347 images: three region updates had
/// lowered the cost 8 times, pxc-pznk).
pub fn global_adjust(ctx: &Ctx<'_>, recon: &mut Recon, candidates: &BTreeMap<usize, Vec<FrameTerm>>) -> bool {
    adjust_all(ctx, recon, candidates, false)
}

/// The global adjustment of a growth step: [`global_adjust`], but a solve that stops short of
/// convergence (its step limit [`crate::Params::growth_solve_iterations`], a stall, a flat cost,
/// the region edge in its last solve) keeps its last accepted values, which never cost more than
/// the values it started from, and the observations that they put over the outlier limit are
/// rejected as after a converged solve. Growth is provisional: the next global adjustment, and the end sequence's checked
/// solve, go on from there. Undone, the state stayed where the local adjustments had left it:
/// on fullframe-2047 the growth adjustments of the main part stopped converging as it grew,
/// the release adjustment lowered its cost from 1.15e7 to 1.30e6 in five solves and kept
/// none of it, no waiting image saw changed inputs, and growth ended with 682 of 2,029 images
/// waiting, which later starts took as parts deformed against it (pxc-pznk).
pub fn growth_adjust(ctx: &Ctx<'_>, recon: &mut Recon, candidates: &BTreeMap<usize, Vec<FrameTerm>>) -> bool {
    adjust_all(ctx, recon, candidates, true)
}

/// The observations of the state that have no valid projection under its calibrations and
/// their valid regions.
fn invalid_observations(ctx: &Ctx<'_>, recon: &Recon) -> Vec<(u32, u32)> {
    let probe = build(ctx, recon, None, &BTreeMap::new());
    lm::residuals(&probe.problem)
        .iter()
        .zip(&probe.keys)
        .filter(|(r, _)| r.is_none())
        .map(|(_, k)| *k)
        .collect()
}

/// [`global_adjust`] (`keep_lower` false) and [`growth_adjust`] (true).
fn adjust_all(
    ctx: &Ctx<'_>,
    recon: &mut Recon,
    candidates: &BTreeMap<usize, Vec<FrameTerm>>,
    keep_lower: bool,
) -> bool {
    // A trace span of the adjustment and one mark per solve (a developer trace: no result
    // changes; plans/fv/platform.md §3.10 rule 7).
    let _span = tracing::info_span!(
        "sfm.adjust",
        images = recon.poses.len(),
        growth = keep_lower,
        terms = candidates.values().map(Vec::len).sum::<usize>()
    )
    .entered();
    let before = recon.clone();
    // The observations with no valid projection under the state's calibrations and regions are
    // rejected first, as after a region update: one of them fails a solve at its start, and the
    // adjustment was undone. Growth adds images whose observations the regions do not hold
    // (fullframe-2047: every growth adjustment of the main component from 298 images on failed
    // at its start, and growth stopped at 1,347 of 2,029 images, pxc-vbws).
    let bad = invalid_observations(ctx, recon);
    if !bad.is_empty() {
        tracing::info!(mark = "sfm.invalid", observations = bad.len());
        reject(recon, &bad);
        recon.prune_points();
    }
    let mut built = build(ctx, recon, None, candidates);
    let mut tested = observability(&built.problem, &ctx.params.observability_limits());
    // A point whose block is rank deficient leaves the whole state without an observability
    // claim, and then no calibration term is free. It is switched off (a refused point: it can
    // return at a later step) and the test runs again. On fullframe-2047 every growth
    // adjustment of the main component from 416 images on had one, and the calibration stayed
    // at its 375-image estimate for the rest of growth (pxc-vbws).
    if let Ok(Observability::NotEstablished { points, .. }) = &tested
        && !points.is_empty()
    {
        tracing::info!(mark = "sfm.undetermined", points = points.len());
        for p in points {
            if let Some(point) = recon.points.get_mut(&built.tracks[*p]) {
                point.on = false;
            }
        }
        built = build(ctx, recon, None, candidates);
        tested = observability(&built.problem, &ctx.params.observability_limits());
    }
    let free = match tested {
        Ok(Observability::Established { held, .. }) => {
            let mut free = candidates.clone();
            for (gt, _) in held {
                let s = built.sensors[gt.sensor];
                if let Some(v) = free.get_mut(&s) {
                    v.retain(|t| *t != gt.term);
                }
            }
            free
        }
        other => {
            let reason = match &other {
                Ok(Observability::NotEstablished { reason, .. }) => reason.clone(),
                Err(e) => e.to_string(),
                Ok(_) => String::new(),
            };
            tracing::info!(mark = "sfm.observability", reason = %reason);
            BTreeMap::new()
        }
    };
    tracing::info!(mark = "sfm.free", terms = free.values().map(Vec::len).sum::<usize>());
    drop(built);
    let movable = free.values().any(|v| !v.is_empty());
    let solves = ctx.params.end_rounds.max(1);
    // A growth solve has its own step limit ([`crate::Params::growth_solve_iterations`]): what
    // it leaves, the next adjustment goes on from.
    let options = if keep_lower {
        let max_iterations = ctx.params.solve.max_iterations.min(ctx.params.growth_solve_iterations);
        parallaxcraft_ba::SolveOptions { max_iterations, ..ctx.params.solve }
    } else {
        ctx.params.solve
    };
    // The outlier rule after the last solve whose values the state keeps.
    let settle = |recon: &mut Recon| {
        let bad = outliers(ctx, &build(ctx, recon, None, &BTreeMap::new()));
        reject(recon, &bad);
        recon.prune_points();
    };
    // The state holds the values of a region update (lower cost than `before`, every observation
    // valid in the regions computed from them).
    let mut updated = false;
    for solve in 1..=solves {
        let mut built = build(ctx, recon, None, &free);
        let solved = lm::solve(&mut built.problem, &options);
        match &solved {
            Ok(r) => tracing::info!(
                mark = "sfm.solve",
                solve,
                stop = ?r.stop,
                iterations = r.iterations,
                start_cost = r.start_cost,
                final_cost = r.final_cost
            ),
            Err(e) => tracing::info!(mark = "sfm.solve", solve, error = %e),
        }
        let stop = solved.map(|r| (r.stop, r.accepted));
        match stop {
            Ok((StopReason::Converged, _)) => {
                write_back(recon, &built);
                settle(recon);
                return true;
            }
            // After a region update, a solve held at the edge with no accepted step leaves the
            // calibration and so the regions as they were: the next solve would be the same one
            // (fullframe-2047, release at 1,552 images: 14 such solves in a row, pxc-7c7e).
            Ok((StopReason::RegionEdge, accepted))
                if movable && solve < solves && (accepted > 0 || solve == 1) =>
            {
                write_back(recon, &built);
                if crate::end::regions_again(ctx, recon).is_err() {
                    updated = false;
                    break;
                }
                let bad = invalid_observations(ctx, recon);
                reject(recon, &bad);
                recon.prune_points();
                updated = true;
            }
            Ok(_) if keep_lower => {
                write_back(recon, &built);
                if crate::end::regions_again(ctx, recon).is_err() {
                    updated = false;
                    break;
                }
                settle(recon);
                return false;
            }
            _ => break,
        }
    }
    if keep_lower && updated {
        settle(recon);
    } else {
        *recon = before;
    }
    false
}

fn local_adjust(ctx: &Ctx<'_>, recon: &mut Recon, new: &BTreeSet<u32>) -> bool {
    // The new images and those that share the most points with them.
    let mut shared: BTreeMap<u32, usize> = BTreeMap::new();
    for p in recon.points.values().filter(|p| p.on) {
        if p.active.iter().any(|i| new.contains(i)) {
            for i in p.active.iter().filter(|i| !new.contains(i)) {
                *shared.entry(*i).or_default() += 1;
            }
        }
    }
    let mut ranked: Vec<(usize, u32)> = shared.into_iter().map(|(i, n)| (n, i)).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut free: BTreeSet<u32> = new.clone();
    free.extend(ranked.iter().take(ctx.params.local_neighbours).map(|(_, i)| *i));
    let mut built = build(ctx, recon, Some(&free), &BTreeMap::new());
    let ok = lm::solve(&mut built.problem, &ctx.params.solve).is_ok_and(|r| r.stop == StopReason::Converged);
    if ok {
        write_back(recon, &built);
        let bad = outliers(ctx, &built);
        reject(recon, &bad);
        recon.prune_points();
    }
    ok
}

/// The 2D–3D correspondences of an image to the switched-on points.
fn correspondences(ctx: &Ctx<'_>, recon: &Recon, image: u32) -> (Vec<PoseCorrespondence>, Vec<u32>) {
    let mut corr = Vec::new();
    let mut ids = Vec::new();
    let Some(camera) = recon.camera_of(ctx, image) else { return (corr, ids) };
    for &(ti, _) in ctx.image_obs.get(&image).map_or(&[][..], |v| v.as_slice()) {
        let id = ctx.input.tracks[ti].id;
        let Some(p) = recon.point_of(id, image).filter(|p| p.on) else { continue };
        let Some(px) = ctx.pixel(ti, image) else { continue };
        let Some(ray) = camera_ray(&camera, &px) else { continue };
        corr.push(PoseCorrespondence { ray, pixel: px, point: p.x });
        ids.push(id);
    }
    (corr, ids)
}

/// A checked pose of a new image from its correspondences, or the reason it waits; `length` is
/// the length of the reconstruction ([`Recon::length`]).
fn pose_of(
    ctx: &Ctx<'_>,
    recon: &Recon,
    image: u32,
    corr: &[PoseCorrespondence],
    length: f64,
    seed: u64,
) -> Result<(Pose, usize), String> {
    if corr.len() < ctx.params.min_pose_inliers {
        return Err(format!("too_few_correspondences ({})", corr.len()));
    }
    let Some(&s) = ctx.image_sensor.get(&image) else { return Err("no_sensor".into()) };
    let Some(camera) = recon.cameras.get(&s).copied() else { return Err("no_calibration".into()) };
    let rotation = hybrid_rotation(ctx, recon, image);
    checked_pose(ctx, &camera, s, corr, length, seed, rotation.as_ref())
        .map(|(pose, inliers)| (pose, inliers.len()))
}

/// The hybrid engine's rotation of a new image ([`Ctx::rotations`]): its averaged rotation `A_i`
/// turned into the frame of the reconstruction by the robust mean `G` of `A_j⁻¹ P_j` over the
/// oriented images of its averaging component (`P_i = A_i G`); `None` with no averaged rotation
/// or no oriented image of its component.
fn hybrid_rotation(ctx: &Ctx<'_>, recon: &Recon, image: u32) -> Option<nalgebra::UnitQuaternion<f64>> {
    let (component, a) = ctx.rotations.get(&image)?;
    let frames: Vec<nalgebra::UnitQuaternion<f64>> = recon
        .poses
        .iter()
        .filter_map(|(j, p)| {
            let (c, aj) = ctx.rotations.get(j)?;
            (c == component).then(|| aj.inverse() * p.rotation)
        })
        .collect();
    let mean = |set: &[nalgebra::UnitQuaternion<f64>]| {
        let first = set.first()?.coords;
        let mut sum = nalgebra::Vector4::zeros();
        for q in set {
            sum += if q.coords.dot(&first) < 0.0 { -q.coords } else { q.coords };
        }
        (sum.norm() > 0.0).then(|| nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::from(sum)))
    };
    let first = mean(&frames)?;
    let limit = ctx.params.global.hybrid_rotation_deg.to_radians();
    let near: Vec<nalgebra::UnitQuaternion<f64>> =
        frames.iter().copied().filter(|g| g.angle_to(&first) <= limit).collect();
    let g = mean(&near)?;
    Some(a * g)
}

/// The pose-validity rule of a new image (plans/fv/sparse.md §5.5): the absolute pose of its
/// correspondences under the calibration `camera` of sensor `s`, single, conditioned, and with
/// its inliers spread over the image; the pose and the indices of its inliers, or the reason.
///
/// With an averaged `rotation` (the hybrid, M1-18) the pose is first solved with the rotation
/// known (two-point translation samples) and taken when it passes the rule and its refined
/// rotation stays within `hybrid_rotation_deg` of the start; otherwise it is solved as without
/// one. The rotation is a start, never a constraint: a start calibration far from the true one
/// biases the averaged rotations by several degrees (the trial's lens scenes).
pub(crate) fn checked_pose(
    ctx: &Ctx<'_>,
    camera: &Camera,
    s: usize,
    corr: &[PoseCorrespondence],
    length: f64,
    seed: u64,
    rotation: Option<&nalgebra::UnitQuaternion<f64>>,
) -> Result<(Pose, Vec<usize>), String> {
    match rotation {
        Some(r) => pose_of_rule(ctx, camera, s, corr, length, seed, Some(r))
            .or_else(|_| pose_of_rule(ctx, camera, s, corr, length, seed, None)),
        None => pose_of_rule(ctx, camera, s, corr, length, seed, None),
    }
}

fn pose_of_rule(
    ctx: &Ctx<'_>,
    camera: &Camera,
    s: usize,
    corr: &[PoseCorrespondence],
    length: f64,
    seed: u64,
    rotation: Option<&nalgebra::UnitQuaternion<f64>>,
) -> Result<(Pose, Vec<usize>), String> {
    if corr.len() < ctx.params.min_pose_inliers {
        return Err(format!("too_few_correspondences ({})", corr.len()));
    }
    let sensor = &ctx.input.sensors[s];
    let p = ctx.params;
    let params = AbsolutePoseParams {
        threshold_px: p.pose_threshold_share * 0.5 * (f64::from(sensor.width) + f64::from(sensor.height)),
        max_iterations: p.pose_max_iterations,
        confidence: p.pose_confidence,
        seed,
        min_inliers: p.min_pose_inliers,
        distinct_rotation: p.distinct_rotation_deg.to_radians(),
        distinct_centre: p.distinct_centre_share * length.max(1e-9),
        ambiguity_support_share: p.ambiguity_support_share,
        ambiguity_rms_ratio: p.ambiguity_rms_ratio,
    };
    let project = |x: &nalgebra::Vector3<f64>| {
        use parallaxcraft_camera::CameraModel;
        camera.project(x).valid_pixel()
    };
    let estimated = match rotation {
        Some(r) => absolute::estimate_with_rotation(corr, &project, &params, r),
        None => absolute::estimate(corr, &project, &params),
    };
    match estimated {
        AbsolutePose::Single(h) => {
            if h.condition < p.pose_min_condition {
                return Err("ill_conditioned_pose".into());
            }
            if let Some(r) = rotation
                && h.pose.rotation.angle_to(r) > p.global.hybrid_rotation_deg.to_radians()
            {
                return Err("rotation_disagrees".into());
            }
            let pixels: Vec<_> = h.inliers.iter().map(|&i| corr[i].pixel).collect();
            if spread_cells(&pixels, sensor.width, sensor.height) < p.pose_spread_cells {
                return Err("poor_inlier_spread".into());
            }
            Ok((h.pose, h.inliers))
        }
        AbsolutePose::Ambiguous { .. } => Err("ambiguous_pose".into()),
        AbsolutePose::NoPose { reason, best_support } => Err(format!("{reason} ({best_support})")),
    }
}

/// The essential matrix of a pair's ray correspondences, for LO-RANSAC: five-point samples
/// (Nistér 2004), the least-squares refit, the first-order epipolar error in pixels.
struct EssentialRays<'a>(&'a RayPairs);

impl Problem for EssentialRays<'_> {
    type Model = nalgebra::Matrix3<f64>;
    fn sample_size(&self) -> usize {
        5
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<Self::Model> {
        let mut a = [nalgebra::Vector3::zeros(); 5];
        let mut b = [nalgebra::Vector3::zeros(); 5];
        for (k, &i) in sample.iter().take(5).enumerate() {
            let Some(p) = self.0.get(i) else { return Vec::new() };
            (a[k], b[k]) = (p.a.ray, p.b.ray);
        }
        essential::five_point(&a, &b)
    }
    fn refit(&self, inliers: &[usize], _model: &Self::Model) -> Option<Self::Model> {
        essential::fit_linear(self.0, inliers)
    }
    fn error(&self, model: &Self::Model, i: usize) -> Option<f64> {
        essential::epipolar_error(model, self.0.get(i)?)
    }
    fn within(&self, model: &Self::Model, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        self.0.epipolar_inliers(model, threshold, at_least)
    }
}

/// The runs of LO-RANSAC of which [`pair_relatives`] keeps the best. One run ended at the wrong
/// minimum for a quarter of the seeds on the hardest pair of `phone-28`.
const PAIR_STARTS: usize = 10;

/// The relative poses of a verified pair (`x_b = R x_a + t`, `t` of unit length) to pose a
/// waiting image from, under the current calibrations: each hypothesis of matching refitted on
/// the pair's tracks, and an estimate of its own from those tracks. Matching made the
/// hypotheses on the start calibration, and one can be far off: on the reference's own phone-28
/// tracks the hypothesis of IMG_5371–IMG_5372 fitted none of the pair's 397 tracks within the
/// pose threshold (median epipolar error 252 px, 2.15° from the reference's relative rotation),
/// and no baseline length fitted IMG_5371's five 2D–3D correspondences (pxc-am3z). The refit:
/// the inliers of the hypothesis at the pose threshold, then the least-squares essential
/// matrix on them while the truncated cost falls (MSAC); a hypothesis with fewer than 8 inliers
/// stays as it is. The estimate: the best of [`PAIR_STARTS`] runs of LO-RANSAC of the essential
/// matrix at the same threshold. Each of them all is then moved to the nearby minimum of the
/// robust cost in pixels ([`essential::refine`]), and the lowest cost is the best run: with a
/// narrow field of view very different essential matrices hold the same tracks within the
/// threshold, and one run ends at any of them. On that pair two minima lie 37° apart with 386
/// and 380 of the 386 tracks, at median errors of 1.4 and 2.4 px; 3 of 12 seeds ended at the
/// second, and the two made the pose ambiguous (pxc-unmu). Either takes the decomposition with
/// the most tracks in front of both cameras.
fn pair_relatives(ctx: &Ctx<'_>, recon: &Recon, pair: &PairIn, tau: f64) -> Vec<Pose> {
    let (Some(ca), Some(cb)) = (recon.camera_of(ctx, pair.a), recon.camera_of(ctx, pair.b)) else {
        return pair.hypotheses.clone();
    };
    let observe = |camera: &Camera, px: &nalgebra::Vector2<f64>| {
        let ray = camera_ray(camera, px)?;
        let d = camera.project_with_derivatives(&ray)?;
        RayObservation::new(ray, &d.d_point)
    };
    let mut pairs = Vec::new();
    for &(ti, _) in ctx.image_obs.get(&pair.a).map_or(&[][..], |v| v.as_slice()) {
        let (Some(pa), Some(pb)) = (ctx.pixel(ti, pair.a), ctx.pixel(ti, pair.b)) else { continue };
        if let (Some(a), Some(b)) = (observe(&ca, &pa), observe(&cb, &pb)) {
            pairs.push(RayPair { a, b });
        }
    }
    let pairs = RayPairs::from(pairs);
    let as_pose = |e: &nalgebra::Matrix3<f64>, set: &[usize]| {
        let rel = essential::relative_pose(e, &pairs, set)?;
        let rotation = nalgebra::UnitQuaternion::from_rotation_matrix(
            &nalgebra::Rotation3::from_matrix_unchecked(rel.rotation),
        );
        Some(Pose { rotation, translation: rel.translation })
    };
    let score = |e: &nalgebra::Matrix3<f64>| {
        let mut set = Vec::new();
        let mut cost = 0.0;
        for (k, pr) in pairs.iter().enumerate() {
            match essential::epipolar_error(e, pr) {
                Some(err) if err <= tau => {
                    set.push(k);
                    cost += err * err;
                }
                _ => cost += tau * tau,
            }
        }
        (set, cost)
    };
    let refined = |e: &nalgebra::Matrix3<f64>, set: Vec<usize>| match essential::refine(e, &pairs, tau) {
        Some((e, _)) => as_pose(&e, &score(&e).0),
        None => as_pose(e, &set),
    };
    let mut out = Vec::new();
    for hyp in &pair.hypotheses {
        let mut e = skew(&hyp.translation) * hyp.rotation.to_rotation_matrix().into_inner();
        let (mut set, mut cost) = score(&e);
        for _ in 0..10 {
            let Some(next) = essential::fit_linear(&pairs, &set) else { break };
            let (next_set, next_cost) = score(&next);
            if next_cost >= cost {
                break;
            }
            (e, set, cost) = (next, next_set, next_cost);
        }
        out.push(if set.len() >= 8 { refined(&e, set).unwrap_or(*hyp) } else { *hyp });
    }
    let p = ctx.params;
    let settings = ransac::Settings {
        threshold: tau,
        confidence: p.pose_confidence,
        max_samples: u32::try_from(p.pose_max_iterations).unwrap_or(u32::MAX),
        lo_rounds: 10,
    };
    let mut rng = Sampler::new(mix_seed(&[u64::from(pair.a), u64::from(pair.b)]));
    let own = (0..PAIR_STARTS)
        .filter_map(|_| ransac::lo_ransac(&EssentialRays(&pairs), &settings, &mut rng))
        .filter(|o| o.inliers.len() >= 8)
        .map(|o| {
            let cost = essential::robust_cost(&o.model, &pairs, tau);
            essential::refine(&o.model, &pairs, tau).unwrap_or((o.model, cost))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    if let Some((e, _)) = own
        && let Some(pose) = as_pose(&e, &score(&e).0)
    {
        out.push(pose);
    }
    out
}

/// A candidate of the pair-anchored pose.
struct PairPose {
    pose: Pose,
    /// Scale inliers (2D–3D) plus two-view matches with the anchor that triangulate.
    support: usize,
    rms_px: f64,
}

/// The pose of a waiting image from a verified pair with an oriented image (the anchor), for
/// an image whose 2D–3D correspondences are too few for absolute pose: the pair's relative
/// pose fixes the rotation and the direction of the baseline, the 2D–3D correspondences fix
/// the one value left, the length of the baseline (a one-point robust fit, then a refit on its
/// inliers). The support is the scale inliers plus the pair's matches to the anchor that
/// triangulate in front of both cameras within the threshold and above the smallest
/// triangulation angle; the pose-validity rule (N_min, spread) and the single-solution rule
/// (no distinct candidate of another hypothesis or anchor within the ambiguity margins) apply
/// to it as to an absolute pose. The local adjustment that follows refines all six values.
/// Method: the hybrid pose of Camposeco et al. 2018 (2D–3D and 2D–2D matches together),
/// reduced to its case of a known relative pose: phone-28's IMG_5371 shares 260 matches with
/// one oriented image and 9 tracks with a third (pxc-2yf2).
///
/// An image with N_min or more correspondences comes here when its absolute pose fitted them but
/// they are bunched in a part of the image (pxc-ezty). Then the pair's pose must fit N_min of
/// them as well: the two estimates come from different matches, and they must agree. With the
/// wrong camera model (the synthetic fisheye room under the frame model) a pair pose fits a few
/// of them by chance, and wrong poses were let in.
fn pair_pose(ctx: &Ctx<'_>, recon: &Recon, image: u32) -> Result<(Pose, usize), String> {
    let p = ctx.params;
    let Some(&s) = ctx.image_sensor.get(&image) else { return Err("no_sensor".into()) };
    let Some(camera) = recon.cameras.get(&s).copied() else { return Err("no_calibration".into()) };
    let sensor = &ctx.input.sensors[s];
    let tau = p.pose_threshold_share * 0.5 * (f64::from(sensor.width) + f64::from(sensor.height));
    let (corr, _) = correspondences(ctx, recon, image);
    let least = if corr.len() < p.min_pose_inliers { p.pair_pose_min_points } else { p.min_pose_inliers };
    let project = |x: &nalgebra::Vector3<f64>| {
        use parallaxcraft_camera::CameraModel;
        camera.project(x).valid_pixel()
    };
    let mut found: Vec<PairPose> = Vec::new();
    for pair in &ctx.input.pairs {
        if pair.kind == SupportKind::Rotation || pair.a == pair.b {
            continue;
        }
        let anchor = if pair.a == image {
            pair.b
        } else if pair.b == image {
            pair.a
        } else {
            continue;
        };
        let (Some(anchor_pose), Some(anchor_camera)) =
            (recon.poses.get(&anchor).copied(), recon.camera_of(ctx, anchor))
        else {
            continue;
        };
        for hyp in &pair_relatives(ctx, recon, pair, tau) {
            // x_b = R x_a + s t: the image's pose is (rotation, t0 + s v).
            let (rotation, t0, v) = if image == pair.b {
                (hyp.rotation * anchor_pose.rotation, hyp.rotation * anchor_pose.translation, hyp.translation)
            } else {
                let inv = hyp.rotation.inverse();
                (inv * anchor_pose.rotation, inv * anchor_pose.translation, -(inv * hyp.translation))
            };
            let at = |scale: f64| Pose { rotation, translation: t0 + v * scale };
            let error = |scale: f64, c: &PoseCorrespondence| {
                project(&at(scale).scene_to_camera(&c.point)).map(|px| px - c.pixel)
            };
            let score = |scale: f64| {
                let mut inliers = Vec::new();
                let mut cost = 0.0;
                for (k, c) in corr.iter().enumerate() {
                    match error(scale, c).map(|e| e.norm()) {
                        Some(e) if e <= tau => {
                            inliers.push(k);
                            cost += e * e;
                        }
                        _ => cost += tau * tau,
                    }
                }
                (inliers, cost)
            };
            // One scale from each correspondence: the ray of its point meets the pixel ray.
            let mut best: Option<(f64, Vec<usize>, f64)> = None;
            for c in &corr {
                let r = c.ray.normalize();
                let u = rotation * c.point + t0;
                let (pu, pv) = (u - r * r.dot(&u), v - r * r.dot(&v));
                let d = pv.norm_squared();
                if d <= 1e-12 * v.norm_squared() {
                    continue;
                }
                let scale = -pv.dot(&pu) / d;
                if !(scale.is_finite() && scale > 0.0) {
                    continue;
                }
                let (inliers, cost) = score(scale);
                if best
                    .as_ref()
                    .is_none_or(|b| inliers.len() > b.1.len() || (inliers.len() == b.1.len() && cost < b.2))
                {
                    best = Some((scale, inliers, cost));
                }
            }
            let Some((mut scale, mut inliers, _)) = best else { continue };
            // Refit the scale on its inliers (Gauss–Newton in one value, numeric derivative).
            for _ in 0..3 {
                let set: Vec<&PoseCorrespondence> = inliers.iter().map(|&k| &corr[k]).collect();
                let cost_at = |sc: f64| -> Option<f64> {
                    set.iter().map(|c| error(sc, c).map(|e| e.norm_squared())).sum::<Option<f64>>()
                };
                let Some(mut cost) = cost_at(scale) else { break };
                for _ in 0..10 {
                    let h = 1e-6 * scale;
                    let (mut jj, mut jr) = (0.0, 0.0);
                    for c in &set {
                        let (Some(e0), Some(ep), Some(em)) =
                            (error(scale, c), error(scale + h, c), error(scale - h, c))
                        else {
                            continue;
                        };
                        let j = (ep - em) / (2.0 * h);
                        jj += j.norm_squared();
                        jr += j.dot(&e0);
                    }
                    if jj <= 0.0 {
                        break;
                    }
                    let step = -jr / jj;
                    let mut alpha = 1.0;
                    let mut moved = false;
                    for _ in 0..8 {
                        let trial = scale + alpha * step;
                        if trial > 0.0
                            && let Some(c) = cost_at(trial)
                            && c < cost
                        {
                            moved = cost - c > 1e-12 * cost;
                            scale = trial;
                            cost = c;
                            break;
                        }
                        alpha *= 0.5;
                    }
                    if !moved {
                        break;
                    }
                }
                let (again, _) = score(scale);
                if again == inliers {
                    break;
                }
                inliers = again;
            }
            if inliers.len() < least {
                continue;
            }
            let pose = at(scale);
            let mut pixels: Vec<nalgebra::Vector2<f64>> = inliers.iter().map(|&k| corr[k].pixel).collect();
            let mut sq: f64 =
                inliers.iter().filter_map(|&k| error(scale, &corr[k])).map(|e| e.norm_squared()).sum();
            // The pair's matches to the anchor that are no point yet: they must triangulate.
            for &(ti, _) in ctx.image_obs.get(&image).map_or(&[][..], |v| v.as_slice()) {
                let id = ctx.input.tracks[ti].id;
                if recon.point_of(id, image).is_some_and(|pt| pt.on) {
                    continue;
                }
                let (Some(px), Some(pa)) = (ctx.pixel(ti, image), ctx.pixel(ti, anchor)) else { continue };
                let (Some(ra), Some(rb)) =
                    (scene_ray(&pose, &camera, &px), scene_ray(&anchor_pose, &anchor_camera, &pa))
                else {
                    continue;
                };
                if triangulation_angle(&ra.direction, &rb.direction) < p.point_min_angle_deg.to_radians() {
                    continue;
                }
                let Some(x) = midpoint(&ra, &rb) else { continue };
                let (Some(e), Some(ea)) = (
                    pixel_error(&pose, &camera, &x, &px),
                    pixel_error(&anchor_pose, &anchor_camera, &x, &pa),
                ) else {
                    continue;
                };
                if e <= tau && ea <= tau {
                    pixels.push(px);
                    sq += e * e;
                }
            }
            if spread_cells(&pixels, sensor.width, sensor.height) < p.pose_spread_cells {
                continue;
            }
            let support = pixels.len();
            found.push(PairPose { pose, support, rms_px: (sq / support.max(1) as f64).sqrt() });
        }
    }
    found.sort_by(|a, b| b.support.cmp(&a.support).then(a.rms_px.total_cmp(&b.rms_px)));
    let Some(best) = found.first() else {
        return Err(format!("too_few_correspondences ({}), no pair pose", corr.len()));
    };
    if best.support < p.min_pose_inliers {
        return Err(format!("too_few_correspondences ({}), pair pose support {}", corr.len(), best.support));
    }
    let length = recon.length().max(1e-9);
    let distinct = |a: &Pose, b: &Pose| {
        a.rotation.angle_to(&b.rotation) > p.distinct_rotation_deg.to_radians()
            || (a.centre() - b.centre()).norm() > p.distinct_centre_share * length
    };
    let rival = found[1..].iter().any(|r| {
        distinct(&r.pose, &best.pose)
            && r.support as f64 >= p.ambiguity_support_share * best.support as f64
            && r.rms_px <= p.ambiguity_rms_ratio * best.rms_px + 0.05 * tau
    });
    if rival {
        return Err("ambiguous_pair_pose".into());
    }
    Ok((best.pose, best.support))
}

/// Adds an oriented image's observations to existing points (within the cap and visible) and
/// triangulates the tracks that now have enough oriented observations.
fn attach(ctx: &Ctx<'_>, recon: &mut Recon, images: &BTreeSet<u32>) {
    let mut touched: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &image in images {
        let (Some(pose), Some(camera), Some(&s)) =
            (recon.poses.get(&image).copied(), recon.camera_of(ctx, image), ctx.image_sensor.get(&image))
        else {
            continue;
        };
        for &(ti, _) in ctx.image_obs.get(&image).map_or(&[][..], |v| v.as_slice()) {
            let key = recon.key_of(ctx.input.tracks[ti].id, image);
            let Some(px) = ctx.pixel(ti, image) else { continue };
            match recon.points.get_mut(&key) {
                Some(p) if p.on => {
                    if pixel_error(&pose, &camera, &p.x, &px).is_some_and(|e| e <= ctx.cap_px(s)) {
                        p.active.insert(image);
                    }
                }
                _ => {
                    touched.insert((ti, key.1));
                }
            }
        }
    }
    let touched: Vec<(usize, usize)> = touched.into_iter().collect();
    add_points(ctx, recon, &touched);
}

/// Adds the points of `tracks` ((track index, component)), none of them switched on in the
/// state, that the rules of a new point allow ([`Recon::new_points`]). Gives their number.
fn add_points(ctx: &Ctx<'_>, recon: &mut Recon, tracks: &[(usize, usize)]) -> usize {
    let points = recon.new_points(ctx, tracks, &Loss::LEAST_SQUARES, &BTreeSet::new(), true);
    let added = points.len();
    recon.points.extend(points);
    added
}

/// Triangulates again every track with two or more oriented observations that has no
/// switched-on point: a refused point can return at the next step (plans/fv/sparse.md §5.5
/// "New points"), with the adjusted poses and calibration, by the same rules as a new point.
pub fn revive_points(ctx: &Ctx<'_>, recon: &mut Recon) -> usize {
    revive_since(ctx, recon, &mut Revival::default())
}

/// What the last revival of a growing part left ([`revive_since`]): the identity of each
/// oriented image then (its pose, calibration and component, [`image_identity`]), and the
/// tracks (track index, component), in order, whose triangulation failed then. A track's
/// triangulation reads only the poses and calibrations of its oriented images (its point is
/// switched off, so it has no start value of its own): while none of them changed, it fails
/// again.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Revival {
    pub seen: BTreeMap<u32, u64>,
    pub refused: Vec<(usize, usize)>,
}

/// The identity of an oriented image for [`Revival`]: the bits of its pose, of its calibration
/// and its component.
fn image_identity(ctx: &Ctx<'_>, recon: &Recon, image: u32, pose: &Pose) -> u64 {
    let (q, t) = pose.to_parts();
    let terms = recon.camera_of(ctx, image).map(|c| c.terms().to_array());
    let component = recon.component_of.get(&image).map_or(u64::MAX, |c| *c as u64);
    fingerprint(
        q.iter()
            .chain(&t)
            .map(|v| v.to_bits())
            .chain(terms.into_iter().flatten().map(f64::to_bits))
            .chain([component]),
    )
}

/// [`revive_points`] after the revival `memo`: a track whose triangulation failed then, none of
/// whose images changed since (pose, calibration, component, oriented or not), is left out (its
/// triangulation would fail again), so the added points are those of a revival of every track.
/// On a large block most of the tracks to revive at a step are the same refused tracks
/// (pxc-b6wg). `memo` becomes this revival.
pub fn revive_since(ctx: &Ctx<'_>, recon: &mut Recon, memo: &mut Revival) -> usize {
    let now: BTreeMap<u32, u64> =
        recon.poses.iter().map(|(i, pose)| (*i, image_identity(ctx, recon, *i, pose))).collect();
    let before: &Revival = memo;
    let unchanged = |i: &u32| now.get(i) == before.seen.get(i);
    let state: &Recon = recon;
    // The tracks with two or more oriented observations in a component and no switched-on point
    // there, in track order: each either refused before with its images unchanged (kept), or
    // triangulated again.
    let candidates: Vec<((usize, usize), bool)> = (0..ctx.input.tracks.len())
        .into_par_iter()
        .with_min_len(4096)
        .filter(|ti| ctx.in_scope(*ti))
        .flat_map_iter(|ti| {
            // The oriented observations of the track, counted in each component.
            let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
            for i in ctx.track_obs[ti].keys() {
                if let Some(c) = state.component_of.get(i).filter(|_| state.poses.contains_key(i)) {
                    *seen.entry(*c).or_default() += 1;
                }
            }
            let id = ctx.input.tracks[ti].id;
            seen.into_iter()
                .filter(move |&(component, n)| {
                    n >= 2 && !state.points.get(&(id, component)).is_some_and(|p| p.on)
                })
                .map(move |(component, _)| {
                    let key = (ti, component);
                    let kept =
                        before.refused.binary_search(&key).is_ok() && ctx.track_obs[ti].keys().all(unchanged);
                    (key, kept)
                })
        })
        .collect();
    let tried: Vec<(usize, usize)> = candidates.iter().filter(|(_, kept)| !kept).map(|(k, _)| *k).collect();
    let mut failed = Vec::new();
    let points =
        recon.new_points_refused(ctx, &tried, &Loss::LEAST_SQUARES, &BTreeSet::new(), true, &mut failed);
    let added = points.len();
    recon.points.extend(points);
    let mut refused: Vec<(usize, usize)> =
        candidates.into_iter().filter(|(_, kept)| *kept).map(|(k, _)| k).chain(failed).collect();
    refused.sort_unstable();
    *memo = Revival { seen: now, refused };
    added
}

/// The median of the largest triangulation angles of the switched-on points, degrees.
fn median_angle(ctx: &Ctx<'_>, recon: &Recon) -> (usize, f64) {
    let mut angles: Vec<f64> =
        recon.points.iter().filter(|(_, p)| p.on).filter_map(|(id, _)| recon.point_angle(ctx, *id)).collect();
    angles.sort_by(f64::total_cmp);
    let n = angles.len();
    (n, if n == 0 { 0.0 } else { angles[n / 2].to_degrees() })
}

struct Trial {
    recon: Recon,
    third: u32,
    points: usize,
    angle: f64,
    hard: bool,
    preferred: bool,
    reason: String,
}

/// Grows a block of three cameras from a pair hypothesis, on a copy.
fn try_start(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    (a, b): (u32, u32),
    hyp: &Pose,
    base: &Recon,
    prior: &Prior,
    seed: u64,
) -> Trial {
    let p = ctx.params;
    let mut recon = base.clone();
    recon.poses.insert(a, Pose::identity());
    recon.poses.insert(b, *hyp);
    recon.component_of.insert(a, 0);
    recon.component_of.insert(b, 0);
    recon.references = vec![a];
    let fail = |recon: Recon, reason: &str| Trial {
        recon,
        third: 0,
        points: 0,
        angle: 0.0,
        hard: false,
        preferred: false,
        reason: reason.to_string(),
    };
    let both: BTreeSet<u32> = [a, b].into_iter().collect();
    attach(ctx, &mut recon, &both);
    let start_terms = staged_terms(ctx, &recon, false, prior);
    if recon.points.values().filter(|p| p.on).count() < p.start_hard_points.min(8) {
        return fail(recon, "too_few_start_points");
    }
    // The pair is adjusted with its start calibration: f and k1 are free in the block of three
    // (sparse §5.5, start candidates). Two cameras that look at one point cannot fix f (their
    // optical axes meet), and the adjustment would wander along that valley.
    if !global_adjust(ctx, &mut recon, &BTreeMap::new()) {
        return fail(recon, "start_pair_not_converged");
    }
    // The third camera: the images with the most correspondences, in a fixed order.
    let mut ranked: Vec<(usize, u32)> = images
        .iter()
        .filter(|i| !recon.poses.contains_key(i) && ctx.usable_sensor(**i).is_some())
        .map(|&i| (correspondences(ctx, &recon, i).0.len(), i))
        .filter(|(n, _)| *n >= p.min_pose_inliers)
        .collect();
    ranked.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    let mut third = None;
    let mut why = String::from("no_third_camera");
    let length = recon.length();
    for (_, i) in ranked.into_iter().take(p.start_third_candidates) {
        let (corr, _) = correspondences(ctx, &recon, i);
        match pose_of(ctx, &recon, i, &corr, length, mix_seed(&[seed, u64::from(i)])) {
            Ok((pose, _)) => {
                third = Some((i, pose));
                break;
            }
            Err(e) => why = format!("third camera {i}: {e}"),
        }
    }
    let Some((third, pose)) = third else { return fail(recon, &why) };
    recon.poses.insert(third, pose);
    recon.component_of.insert(third, 0);
    attach(ctx, &mut recon, &[third].into_iter().collect());
    // The block's conditioning also at its start calibration, on a copy: with f free, a narrow
    // block shrinks f and so widens its own ray angles past the preferred target (pxc-dyxy:
    // dev-lens-pp's first pair, 4.48° at the metadata f, 5.70° at the block's f, 27 % low, was
    // taken at once, and the whole orientation grew from that f to 41 % low with 6 of 14 images
    // left out; judged at the start calibration the search went on to a pair of 63.5°).
    let held = start_terms.values().any(|t| !t.is_empty()).then(|| {
        let mut copy = recon.clone();
        global_adjust(ctx, &mut copy, &BTreeMap::new()).then(|| median_angle(ctx, &copy))
    });
    if !global_adjust(ctx, &mut recon, &start_terms) {
        return fail(recon, "start_block_not_converged");
    }
    for i in [a, b, third] {
        if let Err(e) = recon.pose_valid(ctx, i) {
            return fail(recon, &format!("start image {i}: {e}"));
        }
    }
    if let Some(group) = recon.refuted_groups(ctx, None).first() {
        return fail(recon, &format!("start images {:?}: {}", group.images, group.reason()));
    }
    let (points, angle) = match (median_angle(ctx, &recon), held.flatten()) {
        ((n, deg), Some((hn, hdeg))) => (n.min(hn), deg.min(hdeg)),
        (free, None) => free,
    };
    let hard = points >= p.start_hard_points && angle >= p.start_hard_angle_deg;
    let preferred = hard && points >= p.start_preferred_points && angle >= p.start_preferred_angle_deg;
    let reason = if hard {
        String::new()
    } else {
        format!("start below the hard criteria ({points} points, median angle {angle:.2}°)")
    };
    Trial { recon, third, points, angle, hard, preferred, reason }
}

/// The growth forecast of a start pair (plans/fv/sparse.md §5.5 "Start pair"): the images of
/// `eligible` that growth can reach from the pair, by the track graph alone. A track with
/// observations in two reached images counts as a point; an image is reached when it sees
/// N_min such points over the stated count of grid cells, the count and spread parts of the
/// pose-validity rule. No geometry is tested: the forecast orders the candidates, and the
/// start test decides. The set does not depend on the order of the steps (a reached image only
/// adds points), and a pair inside a reached set reaches no image outside it.
fn forecast(ctx: &Ctx<'_>, eligible: &BTreeSet<u32>, a: u32, b: u32) -> BTreeSet<u32> {
    let p = ctx.params;
    let mut seen = vec![0u8; ctx.input.tracks.len()];
    let mut support: BTreeMap<u32, (usize, u16)> = BTreeMap::new();
    let mut reached: BTreeSet<u32> = [a, b].into_iter().collect();
    let mut queue = vec![a, b];
    while let Some(i) = queue.pop() {
        for &(ti, _) in ctx.image_obs.get(&i).map_or(&[][..], |v| v.as_slice()) {
            seen[ti] = seen[ti].saturating_add(1);
            if seen[ti] != 2 {
                continue;
            }
            // The track is a point from here on: each image that waits and sees it gains one.
            for &j in ctx.track_obs[ti].keys() {
                if reached.contains(&j) || !eligible.contains(&j) {
                    continue;
                }
                let (Some(px), Some(&s)) = (ctx.pixel(ti, j), ctx.image_sensor.get(&j)) else { continue };
                let sensor = &ctx.input.sensors[s];
                let e = support.entry(j).or_default();
                e.0 += 1;
                e.1 |= cell_bit(&px, sensor.width, sensor.height);
                if e.0 >= p.min_pose_inliers && e.1.count_ones() as usize >= p.pose_spread_cells {
                    reached.insert(j);
                    queue.push(j);
                }
            }
        }
    }
    reached
}

/// The start candidates in the order of their test (plans/fv/sparse.md §5.5 "Start pair"): by
/// their robust matches times the count of images that the growth forecast reaches from them,
/// then by their robust matches, then by their images. A forecast is made only when the order
/// needs it: until then a candidate has the bound of the smallest reached set so far that holds
/// both its images, or of all eligible images, and the candidate with the largest value is
/// given once its value is exact. Where every pair reaches every image this is the order of the
/// robust matches, with one forecast for each candidate given.
struct StartOrder<'a> {
    ctx: &'a Ctx<'a>,
    eligible: BTreeSet<u32>,
    /// The largest first.
    heap: BinaryHeap<Ranked>,
    reached: Vec<BTreeSet<u32>>,
}

/// A start candidate in the order: (value, robust matches, images, pair index, the value is
/// exact).
type Ranked = (u64, usize, Reverse<(u32, u32)>, usize, bool);

impl<'a> StartOrder<'a> {
    /// `candidates`: (robust matches, a, b, pair index).
    fn new(ctx: &'a Ctx<'a>, eligible: BTreeSet<u32>, candidates: Vec<(usize, u32, u32, usize)>) -> Self {
        let by_reach = ctx.params.start_by_reach;
        let all = if by_reach { eligible.len() as u64 } else { 1 };
        let heap = candidates
            .into_iter()
            .map(|(robust, a, b, k)| (robust as u64 * all, robust, Reverse((a, b)), k, !by_reach))
            .collect();
        Self { ctx, eligible, heap, reached: Vec::new() }
    }

    /// The next candidate: its images and its pair index.
    fn next(&mut self) -> Option<(u32, u32, usize)> {
        while let Some((value, robust, Reverse((a, b)), k, exact)) = self.heap.pop() {
            if exact {
                return Some((a, b, k));
            }
            let inside =
                self.reached.iter().filter(|r| r.contains(&a) && r.contains(&b)).map(BTreeSet::len).min();
            let bound = robust as u64 * inside.unwrap_or(self.eligible.len()) as u64;
            if bound < value {
                self.heap.push((bound, robust, Reverse((a, b)), k, false));
                continue;
            }
            let reach = forecast(self.ctx, &self.eligible, a, b);
            self.heap.push((robust as u64 * reach.len() as u64, robust, Reverse((a, b)), k, true));
            self.reached.push(reach);
        }
        None
    }
}

/// A component that started: its state after the start block, how it started, and the reason
/// of each image that is not oriented so far.
struct Started {
    recon: Recon,
    /// `None` for a part that grows from a base component.
    start: Option<StartInfo>,
    reasons: BTreeMap<u32, String>,
}

/// The start of a component (plans/fv/sparse.md §5.5 "Start pair"): the calibration copies
/// (from the start calibration of each sensor, or from a start before, [`Prior`]), the start
/// candidates, and the block of three cameras. `Err`: no valid start, with the reasons.
fn start(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    prior: &Prior,
    seed: u64,
) -> Result<Started, Box<Reconstruction>> {
    let p = ctx.params;
    let mut not_oriented: BTreeMap<u32, String> = BTreeMap::new();
    let mut base = Recon {
        cameras: BTreeMap::new(),
        poses: BTreeMap::new(),
        component_of: BTreeMap::new(),
        references: vec![],
        points: BTreeMap::new(),
        principal: BTreeMap::new(),
        focal: BTreeMap::new(),
    };
    for &i in images {
        let Some(&s) = ctx.image_sensor.get(&i) else { continue };
        let sensor = &ctx.input.sensors[s];
        if let SensorStart::NoFocalLength { reason } = &sensor.start {
            not_oriented.insert(i, format!("no_focal_length: {reason}"));
            continue;
        }
        if base.cameras.contains_key(&s) {
            continue;
        }
        if let Some(c) = prior.cameras.get(&s) {
            base.cameras.insert(s, *c);
            continue;
        }
        match Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms) {
            Ok(c) => {
                base.cameras.insert(s, c);
            }
            Err(e) => {
                not_oriented.insert(i, format!("calibration_not_usable: {e}"));
            }
        }
    }
    let usable = |i: u32| ctx.usable_sensor(i).is_some_and(|s| base.cameras.contains_key(&s));
    // Start candidates: pairs with an admissible hypothesis, by their count of robust matches.
    // A pair with no robust match is no candidate; it is named in the refusals.
    // Each pair on its own, on the threads of the task, kept in pair order.
    let scored: Vec<(usize, usize)> = ctx
        .input
        .pairs
        .par_iter()
        .enumerate()
        .filter_map(|(k, pair)| {
            if pair.kind == SupportKind::Rotation || pair.hypotheses.is_empty() {
                return None;
            }
            if !(images.contains(&pair.a) && images.contains(&pair.b) && usable(pair.a) && usable(pair.b)) {
                return None;
            }
            let (ca, cb) = (base.camera_of(ctx, pair.a)?, base.camera_of(ctx, pair.b)?);
            let mut best = 0;
            for hyp in &pair.hypotheses {
                let rt = hyp.rotation.inverse();
                let mut n = 0;
                for &(ti, _) in ctx.image_obs.get(&pair.a).map_or(&[][..], |v| v.as_slice()) {
                    let (Some(pa), Some(pb)) = (ctx.pixel(ti, pair.a), ctx.pixel(ti, pair.b)) else {
                        continue;
                    };
                    let (Some(ra), Some(rb)) = (camera_ray(&ca, &pa), camera_ray(&cb, &pb)) else { continue };
                    if triangulation_angle(&ra, &(rt * rb)) > p.start_robust_angle_deg.to_radians() {
                        n += 1;
                    }
                }
                best = best.max(n);
            }
            Some((k, best))
        })
        .collect();
    let mut candidates: Vec<(usize, u32, u32, usize)> = Vec::new();
    let mut refused = Vec::new();
    for (k, best) in scored {
        let pair = &ctx.input.pairs[k];
        if best > 0 {
            candidates.push((best, pair.a, pair.b, k));
        } else {
            refused.push(format!(
                "pair ({}, {}): too_little_parallax (no match above {}°)",
                pair.a, pair.b, p.start_robust_angle_deg
            ));
        }
    }
    let eligible: BTreeSet<u32> = images.iter().copied().filter(|i| usable(*i)).collect();
    let mut order = StartOrder::new(ctx, eligible, candidates);
    let mut chosen: Option<(Trial, u32, u32)> = None;
    let mut weak_best: Option<(Trial, u32, u32)> = None;
    for _ in 0..p.start_candidates {
        let Some((a, b, k)) = order.next() else { break };
        let pair = &ctx.input.pairs[k];
        let trials: Vec<Trial> = pair
            .hypotheses
            .iter()
            .enumerate()
            .map(|(h, hyp)| {
                try_start(
                    ctx,
                    images,
                    (a, b),
                    hyp,
                    &base,
                    prior,
                    mix_seed(&[seed, u64::from(a), u64::from(b), h as u64]),
                )
            })
            .collect();
        let mut passing: Vec<Trial> = Vec::new();
        for t in trials {
            if t.hard {
                passing.push(t);
            } else {
                refused.push(format!("pair ({a}, {b}): {}", t.reason));
            }
        }
        // Two passing hypotheses that are distinct solutions: the start is deferred.
        if passing.len() > 1 {
            let rel = |t: &Trial| t.recon.poses.get(&b).copied();
            let (r0, r1) = (rel(&passing[0]), rel(&passing[1]));
            let distinct = match (r0, r1) {
                (Some(x), Some(y)) => {
                    x.rotation.angle_to(&y.rotation) > p.distinct_rotation_deg.to_radians()
                        || triangulation_angle(&x.centre(), &y.centre())
                            > p.distinct_rotation_deg.to_radians()
                }
                _ => true,
            };
            if distinct {
                let what = if pair.kind == SupportKind::Planar {
                    "ambiguous_planar_initialization"
                } else {
                    "ambiguous_narrow_angle_start"
                };
                refused.push(format!("pair ({a}, {b}): {what}"));
                continue;
            }
        }
        let Some(t) =
            passing.into_iter().max_by(|x, y| x.points.cmp(&y.points).then(x.angle.total_cmp(&y.angle)))
        else {
            continue;
        };
        if t.preferred {
            chosen = Some((t, a, b));
            break;
        }
        let better = weak_best.as_ref().is_none_or(|(w, _, _)| (t.points, t.angle) > (w.points, w.angle));
        if better {
            weak_best = Some((t, a, b));
        }
    }
    let weak = chosen.is_none();
    let Some((trial, a, b)) = chosen.or(weak_best) else {
        let reason = if refused.is_empty() {
            "no_valid_start: no pair with an admissible relative pose".to_string()
        } else {
            format!("no_valid_start: {}", refused.join("; "))
        };
        for &i in images {
            not_oriented.entry(i).or_insert_with(|| reason.clone());
        }
        return Err(Box::new(Reconstruction {
            recon: None,
            start: None,
            not_oriented,
            earlier: vec![],
            base: vec![],
            base_links: vec![],
        }));
    };
    let start = StartInfo {
        a,
        b,
        third: trial.third,
        weak,
        points: trial.points,
        median_angle_deg: trial.angle,
        refused,
    };
    Ok(Started { recon: trial.recon, start: Some(start), reasons: not_oriented })
}

/// The base components of a continued run that keep a camera in `images` (a component of the
/// view graph), in the order of the base: the parts that its growth begins from.
fn base_parts(ctx: &Ctx<'_>, images: &BTreeSet<u32>) -> Vec<usize> {
    let Some(base) = &ctx.input.base else { return vec![] };
    base.components
        .iter()
        .enumerate()
        .filter(|(_, c)| c.cameras.iter().any(|k| images.contains(&k.image)))
        .map(|(k, _)| k)
        .collect()
}

/// The images of `images` that the run orients: all of them for a new start, the targets of a
/// continued run.
fn targets_in(ctx: &Ctx<'_>, images: &BTreeSet<u32>) -> BTreeSet<u32> {
    match &ctx.input.base {
        None => images.clone(),
        Some(base) => base.targets.iter().copied().filter(|i| images.contains(i)).collect(),
    }
}

/// The images of the growth of base part `k`: its kept cameras in `images` and every target
/// of `images` (each base part tries all of them, plans/fv/sparse.md §5.5 "Continuing an
/// orientation", "Growth").
fn base_left(ctx: &Ctx<'_>, k: usize, images: &BTreeSet<u32>) -> BTreeSet<u32> {
    let mut left = targets_in(ctx, images);
    if let Some(c) = ctx.input.base.as_ref().and_then(|b| b.components.get(k)) {
        left.extend(c.cameras.iter().map(|c| c.image).filter(|i| images.contains(i)));
    }
    left
}

/// The state that the growth of base component `k` begins from: its kept cameras in `images`
/// with their base poses (never variables, [`Ctx::held`]), the base calibrations (the sensors'
/// start terms, held), and the points of the changed tracks that the kept cameras see: the base
/// point as start value where the track has one, its base support on the kept cameras; the
/// others triangulated by the rules of a new point.
fn base_start(ctx: &Ctx<'_>, k: usize, images: &BTreeSet<u32>) -> Result<Started, String> {
    let base = ctx.input.base.as_ref().ok_or("the input has no base")?;
    let c = base.components.get(k).ok_or_else(|| format!("no base component {k}"))?;
    let mut recon = Recon {
        cameras: BTreeMap::new(),
        poses: BTreeMap::new(),
        component_of: BTreeMap::new(),
        references: vec![],
        points: BTreeMap::new(),
        principal: BTreeMap::new(),
        focal: BTreeMap::new(),
    };
    for cam in c.cameras.iter().filter(|c| images.contains(&c.image)) {
        let s = *ctx
            .image_sensor
            .get(&cam.image)
            .ok_or_else(|| format!("kept image {} has no sensor", cam.image))?;
        if let std::collections::btree_map::Entry::Vacant(e) = recon.cameras.entry(s) {
            let sensor = &ctx.input.sensors[s];
            let camera = Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms)
                .map_err(|e| format!("base calibration of sensor {s}: {e}"))?;
            e.insert(camera);
        }
        recon.poses.insert(cam.image, pose_from_bits(&cam.pose)?);
        recon.component_of.insert(cam.image, 0);
        if cam.principal != [0.0, 0.0] {
            recon.principal.insert(cam.image, nalgebra::Vector2::from(cam.principal));
        }
        if cam.focal != 0.0 {
            recon.focal.insert(cam.image, cam.focal);
        }
    }
    let reference =
        c.reference.filter(|r| recon.poses.contains_key(r)).or_else(|| recon.poses.keys().next().copied());
    recon.references = reference.into_iter().collect();
    // The calibration copies of the targets' other sensors, from their start calibration.
    let mut reasons = BTreeMap::new();
    for i in targets_in(ctx, images) {
        let Some(&s) = ctx.image_sensor.get(&i) else { continue };
        if recon.cameras.contains_key(&s) {
            continue;
        }
        let sensor = &ctx.input.sensors[s];
        if let SensorStart::NoFocalLength { reason } = &sensor.start {
            reasons.insert(i, format!("no_focal_length: {reason}"));
            continue;
        }
        match Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms) {
            Ok(c) => {
                recon.cameras.insert(s, c);
            }
            Err(e) => {
                reasons.insert(i, format!("calibration_not_usable: {e}"));
            }
        }
    }
    for p in &c.changed {
        let Some(&ti) = ctx.track_index.get(&p.track) else { continue };
        let active: BTreeSet<u32> = p
            .support
            .iter()
            .copied()
            .filter(|i| recon.poses.contains_key(i) && ctx.track_obs[ti].contains_key(i))
            .collect();
        if active.len() >= 2 {
            recon.points.insert((p.track, 0), Point { x: nalgebra::Vector3::from(p.x), active, on: true });
        }
    }
    revive_points(ctx, &mut recon);
    Ok(Started { recon, start: None, reasons })
}

/// The state of base component `k` alone ([`base_start`] on its kept images: their base poses,
/// the base calibrations, the points of the changed tracks that two of them see): the part of a
/// base component that no sub-model of a partitioned continued run grew from ([`crate::merge`]).
pub(crate) fn base_alone(ctx: &Ctx<'_>, k: usize) -> Result<Recon, String> {
    let c = ctx
        .input
        .base
        .as_ref()
        .and_then(|b| b.components.get(k))
        .ok_or_else(|| format!("no base component {k}"))?;
    let images: BTreeSet<u32> = c.cameras.iter().map(|c| c.image).collect();
    base_start(ctx, k, &images).map(|s| s.recon)
}

/// An image whose pose passed in two or more base parts stays in the part where it has the most
/// active observations, the lowest base component on a tie, and leaves the others; the part
/// that keeps it records the base components that it links (plans/fv/sparse.md §5.5
/// "Continuing an orientation", "Growth"). `parts` are the finished base parts, in base order.
fn resolve_doubles(ctx: &Ctx<'_>, parts: &mut [ReconRecord]) -> Result<(), String> {
    let mut posed_in: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (j, r) in parts.iter().enumerate() {
        for (i, _) in &r.poses {
            if !ctx.held(*i) {
                posed_in.entry(*i).or_default().push(j);
            }
        }
    }
    posed_in.retain(|_, v| v.len() >= 2);
    if posed_in.is_empty() {
        return Ok(());
    }
    let mut recons: Vec<Recon> = parts
        .iter()
        .map(|r| r.recon(ctx.input).ok_or_else(|| "a base part has no valid state".to_string()))
        .collect::<Result<_, _>>()?;
    let mut links: Vec<Vec<(u32, Vec<usize>)>> = vec![vec![]; parts.len()];
    for (i, js) in &posed_in {
        // The most active observations, then the first part (the lowest base component).
        let Some(&win) = js.iter().max_by_key(|&&j| (recons[j].active_count(ctx, *i), Reverse(j))) else {
            continue;
        };
        for &j in js.iter().filter(|&&j| j != win) {
            recons[j].remove_image(*i);
            recons[j].prune_points();
        }
        let comps = js.iter().flat_map(|&j| parts[j].base.iter().copied()).collect::<BTreeSet<_>>();
        links[win].push((*i, comps.into_iter().collect()));
    }
    for ((r, recon), l) in parts.iter_mut().zip(recons).zip(links) {
        let images: BTreeSet<u32> = r.images.iter().copied().collect();
        let mut again = ReconRecord::of(
            &images,
            &Reconstruction {
                recon: Some(recon),
                start: r.start.clone(),
                not_oriented: r.not_oriented.iter().cloned().collect(),
                earlier: vec![],
                base: r.base.clone(),
                base_links: r.base_links.clone(),
            },
        );
        again.base_links.extend(l);
        *r = again;
    }
    Ok(())
}

/// The oriented images that count for the global-adjustment share: this run's (a kept camera is
/// no variable).
fn grown(ctx: &Ctx<'_>, recon: &Recon) -> usize {
    if ctx.hold.any() { recon.poses.keys().filter(|i| !ctx.held(**i)).count() } else { recon.poses.len() }
}

/// The images of the component that are not oriented, each with its reason.
fn finish(
    images: &BTreeSet<u32>,
    recon: Recon,
    start: Option<StartInfo>,
    mut reasons: BTreeMap<u32, String>,
    base: Option<usize>,
) -> Reconstruction {
    for &i in images {
        if recon.poses.contains_key(&i) {
            reasons.remove(&i);
        } else {
            reasons.entry(i).or_insert_with(|| "no_correspondences".into());
        }
    }
    Reconstruction {
        recon: Some(recon),
        start,
        not_oriented: reasons,
        earlier: vec![],
        base: base.into_iter().collect(),
        base_links: vec![],
    }
}

/// The seed of a start of a component: the component's seed for its first start, and that seed
/// mixed with the count of the starts before for a later one.
fn start_seed(seed: u64, earlier: usize) -> u64 {
    if earlier == 0 { seed } else { mix_seed(&[seed, 0x6e65_7773_7461_7274, earlier as u64]) }
}

/// The images for a new start when the growth of a start on `images` has ended
/// (plans/fv/sparse.md §5.5 "Components"): those that it did not orient, when the rule is on
/// and they can hold a start block (three images).
fn left_over(ctx: &Ctx<'_>, images: &BTreeSet<u32>, recon: &Recon) -> Option<BTreeSet<u32>> {
    let left: BTreeSet<u32> = images.iter().copied().filter(|i| !recon.poses.contains_key(i)).collect();
    (ctx.params.start_again && left.len() >= 3).then_some(left)
}

/// Reconstructs one component of the view graph, its growth to the end in one call: a start
/// and its growth, then a new start on the images that growth did not reach, until no start is
/// valid. A later start that is not valid leaves no reconstruction: its images keep the
/// reasons that the starts before gave them.
pub fn reconstruct(ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
    crate::engine(ctx.params).reconstruct(ctx, images, seed)
}

/// [`reconstruct`] by the hybrid engine: the incremental engine with the averaged rotations of
/// the component as the start of each new pose ([`Ctx::rotations`]); a continued run, or a
/// component with no averaged rotation, grows as the incremental engine does.
pub fn reconstruct_hybrid(ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
    match hybrid_ctx(ctx, images, seed) {
        Some(h) => reconstruct_incremental(&h, images, seed),
        None => reconstruct_incremental(ctx, images, seed),
    }
}

/// The context of the hybrid engine for a component: `None` when the context already has its
/// rotations, the run is a continued one, or the averaging gives none.
fn hybrid_ctx<'a>(ctx: &Ctx<'a>, images: &BTreeSet<u32>, seed: u64) -> Option<Ctx<'a>> {
    if !ctx.rotations.is_empty() || ctx.input.base.is_some() {
        return None;
    }
    let rotations = crate::global::hybrid_rotations(ctx, images, seed);
    (!rotations.is_empty()).then(|| ctx.with_rotations(rotations))
}

/// [`reconstruct`] by the incremental engine.
pub fn reconstruct_incremental(ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
    if ctx.input.base.is_some() {
        return reconstruct_continued(ctx, images, seed);
    }
    // One start on `left` with its growth, and the images for the start after it.
    let part = |left: &BTreeSet<u32>, prior: &Prior, seed: u64| match start(ctx, left, prior, seed) {
        Ok(Started { mut recon, start, mut reasons }) => {
            let mut growth = Growth::begin(ctx, left, &recon, &reasons);
            while !grow_step(ctx, &mut recon, &mut reasons, &mut growth, prior, seed) {}
            let next = left_over(ctx, left, &recon);
            (finish(left, recon, start, reasons, None), next)
        }
        Err(none) => (*none, None),
    };
    let (mut last, mut next) = part(images, &Prior::default(), seed);
    let mut earlier: Vec<Reconstruction> = Vec::new();
    while let Some(left) = next {
        let prior = Prior::of_reconstructions(ctx, earlier.iter().chain([&last]));
        let (later, after) = part(&left, &prior, start_seed(seed, earlier.len() + 1));
        if later.recon.is_none() {
            break;
        }
        earlier.push(std::mem::replace(&mut last, later));
        next = after;
    }
    last.earlier = earlier;
    last
}

/// [`reconstruct`] of a continued run: the segment chain run to its end in one call.
fn reconstruct_continued(ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
    let mut previous: Option<ReconRecord> = None;
    let record = loop {
        match reconstruct_segment(ctx, images, seed, previous.as_ref(), false) {
            Ok(SegmentEnd::Continue(r)) => previous = Some(r),
            Ok(SegmentEnd::NoMoreImages(r) | SegmentEnd::NoStart(r) | SegmentEnd::MaximumLength(r)) => {
                break r;
            }
            Err(e) => {
                let not_oriented =
                    images.iter().map(|i| (*i, format!("reconstruction_failed: {e}"))).collect();
                return Reconstruction {
                    recon: None,
                    start: None,
                    not_oriented,
                    earlier: vec![],
                    base: vec![],
                    base_links: vec![],
                };
            }
        }
    };
    let of = |r: &ReconRecord| Reconstruction {
        recon: r.recon(ctx.input),
        start: r.start.clone(),
        not_oriented: r.not_oriented.iter().cloned().collect(),
        earlier: vec![],
        base: r.base.clone(),
        base_links: r.base_links.clone(),
    };
    let mut last = of(&record);
    last.earlier = record.earlier.iter().map(of).collect();
    last
}

/// The part that the growth of a component goes on with when a part has ended (`done` holds
/// the finished parts, the last one included): the next base part of a continued run; after
/// the last base part, the images posed in two of them resolved ([`resolve_doubles`]) and a new
/// start on the targets that no base part reached; after a start, a new start on `after`, the
/// images that it did not reach. `None`: growth has ended.
fn next_part(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    done: &mut [ReconRecord],
    after: Option<BTreeSet<u32>>,
    seed: u64,
) -> Result<Option<(BTreeSet<u32>, Started)>, String> {
    let bases = base_parts(ctx, images);
    if let Some(&k) = bases.get(done.len()) {
        return Ok(Some((base_left(ctx, k, images), base_start(ctx, k, images)?)));
    }
    let left = if !bases.is_empty() && done.len() == bases.len() {
        resolve_doubles(ctx, done)?;
        let posed: BTreeSet<u32> = done.iter().flat_map(|r| r.poses.iter().map(|(i, _)| *i)).collect();
        let left: BTreeSet<u32> =
            targets_in(ctx, images).into_iter().filter(|i| !posed.contains(i)).collect();
        (ctx.params.start_again && left.len() >= 3).then_some(left)
    } else {
        after
    };
    let prior = Prior::of_records(ctx, done);
    Ok(left.and_then(|l| self::start(ctx, &l, &prior, start_seed(seed, done.len())).ok().map(|s| (l, s))))
}

/// How a reconstruction segment ended.
#[derive(Clone, Debug, PartialEq)]
pub enum SegmentEnd {
    /// Growth goes on in the next segment: the state with its growth state.
    Continue(ReconRecord),
    /// No more images can be added: the finished reconstruction.
    NoMoreImages(ReconRecord),
    /// The component did not start (no valid start): the record with the reasons.
    NoStart(ReconRecord),
    /// The last segment of the chain ended before growth did: the reconstruction so far; each
    /// image that still waited is not oriented with the reason `segment_limit`.
    MaximumLength(ReconRecord),
}

/// One segment of the reconstruction chain of a component (plans/fv/jobs.md §4.3): segment 1
/// (`previous` is `None`) finds the start and grows; a later one continues from the committed
/// state of the one before. A segment ends after the growth step that reaches
/// [`crate::Params::growth_work_per_segment`], or when growth ends with no new start; `last`:
/// the chain allows no further segment. The state
/// holds every value that an equal continuation needs, so a chain cut anywhere gives the
/// result of [`reconstruct`] in one call.
pub fn reconstruct_segment(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    seed: u64,
    previous: Option<&ReconRecord>,
    last: bool,
) -> Result<SegmentEnd, String> {
    // The engines of the M1-18 trial: the global engine in one segment; the hybrid grows in
    // segments with its rotations (computed again in each segment, the same each time).
    match ctx.params.global.engine {
        crate::Engine::Global if ctx.input.base.is_none() => {
            if previous.is_some() {
                return Err("the global engine has one segment".into());
            }
            let r = crate::global::reconstruct(ctx, images, seed);
            let record = ReconRecord::of(images, &r);
            return Ok(if r.recon.is_none() {
                SegmentEnd::NoStart(record)
            } else {
                SegmentEnd::NoMoreImages(record)
            });
        }
        crate::Engine::Hybrid => {
            if let Some(h) = hybrid_ctx(ctx, images, seed) {
                return reconstruct_segment(&h, images, seed, previous, last);
            }
        }
        _ => {}
    }
    // A continued run begins from its base parts, in base order ([`next_part`]).
    let bases = base_parts(ctx, images);
    // The finished reconstructions of the parts before the current one, the images given to
    // the current part, and its state.
    let (mut done, mut left, mut recon, mut start, mut reasons, mut growth) = match previous {
        None => {
            let first = match bases.first() {
                Some(&k) => Ok((base_left(ctx, k, images), base_start(ctx, k, images)?)),
                None => self::start(ctx, images, &Prior::default(), seed).map(|s| (images.clone(), s)),
            };
            match first {
                Ok((left, Started { recon, start, reasons })) => {
                    let growth = Growth::begin(ctx, &left, &recon, &reasons);
                    (Vec::new(), left, recon, start, reasons, growth)
                }
                Err(none) => return Ok(SegmentEnd::NoStart(ReconRecord::of(images, &none))),
            }
        }
        Some(rec) => {
            if rec.images != images.iter().copied().collect::<Vec<_>>() {
                return Err("the state is of another component".into());
            }
            let state = rec.growth.as_ref().ok_or("the state before has no growth to continue")?;
            if rec.start.is_none() && rec.base.is_empty() {
                return Err("the state before has no start".into());
            }
            let recon = growing_recon(ctx, rec, state, &Prior::of_records(ctx, &rec.earlier))?;
            let reasons = rec.not_oriented.iter().cloned().collect();
            let left = match rec.base.first() {
                Some(&k) => base_left(ctx, k, images),
                None => {
                    let taken: BTreeSet<u32> =
                        rec.earlier.iter().flat_map(|e| e.poses.iter().map(|(i, _)| *i)).collect();
                    targets_in(ctx, images).into_iter().filter(|i| !taken.contains(i)).collect()
                }
            };
            (rec.earlier.clone(), left, recon, rec.start.clone(), reasons, Growth::from_state(state)?)
        }
    };
    // The record of the chain: the current reconstruction, with those of the parts before.
    let chain = |done: Vec<ReconRecord>, mut current: ReconRecord| {
        current.images = images.iter().copied().collect();
        current.earlier = done;
        current
    };
    let mut prior = Prior::of_records(ctx, &done);
    let mut work = 0;
    // Each step has two oriented images or more, so the loop ends.
    while work < ctx.params.growth_work_per_segment.max(1) {
        let ended =
            grow_step(ctx, &mut recon, &mut reasons, &mut growth, &prior, start_seed(seed, done.len()));
        work += recon.poses.len().max(1);
        if !ended {
            continue;
        }
        // The growth of this part has ended: growth goes on from the next part, a base part or
        // a new start on the images that it did not reach; with none the chain ends.
        let after = left_over(ctx, &left, &recon);
        let finished = finish(&left, recon, start, reasons, bases.get(done.len()).copied());
        done.push(ReconRecord::of(&left, &finished));
        let next = next_part(ctx, images, &mut done, after, seed)?;
        prior = Prior::of_records(ctx, &done);
        let Some((l, s)) = next else {
            let current = done.pop().ok_or("no part")?;
            return Ok(SegmentEnd::NoMoreImages(chain(done, current)));
        };
        growth = Growth::begin(ctx, &l, &s.recon, &s.reasons);
        (left, recon, start, reasons) = (l, s.recon, s.start, s.reasons);
    }
    let base = bases.get(done.len()).copied();
    if last {
        for i in growth.waiting.keys() {
            if recon.poses.contains_key(i) || reasons.get(i).is_some_and(|r| r.starts_with("retry_limit")) {
                continue;
            }
            let why = reasons
                .get(i)
                .map_or_else(|| "segment_limit".to_string(), |r| format!("segment_limit (last: {r})"));
            reasons.insert(*i, why);
        }
        let cut = finish(&left, recon, start, reasons, base);
        return Ok(SegmentEnd::MaximumLength(chain(done, ReconRecord::of(&left, &cut))));
    }
    let poses = recon.poses.iter().map(|(i, p)| (*i, pose_bits(p))).collect();
    let regions = recon.cameras.iter().map(|(s, c)| region_record(*s, c.region())).collect();
    let current = Reconstruction {
        recon: Some(recon),
        start,
        not_oriented: reasons,
        earlier: vec![],
        base: base.into_iter().collect(),
        base_links: vec![],
    };
    let mut record = chain(done, ReconRecord::of(&left, &current));
    record.growth = Some(growth.state(poses, regions));
    Ok(SegmentEnd::Continue(record))
}

/// The growth state again from a record: each calibration copy has the valid region of the
/// calibration that the start began from (the sensor's start calibration, or the copy of a
/// start before, [`Prior`]), as in growth (a solve changes the terms, not the region).
fn growing_recon(
    ctx: &Ctx<'_>,
    rec: &ReconRecord,
    state: &GrowthState,
    prior: &Prior,
) -> Result<Recon, String> {
    let reference = rec.reference.ok_or("the state before has no reference image")?;
    let mut cameras = BTreeMap::new();
    for (s, terms) in &rec.sensors {
        let sensor = ctx.input.sensors.get(*s).ok_or_else(|| format!("no sensor {s}"))?;
        let begun = match prior.cameras.get(s) {
            Some(c) => Ok(*c),
            None => Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms),
        };
        let mut camera = begun.and_then(|c| c.with_terms(*terms)).map_err(|e| format!("sensor {s}: {e}"))?;
        if let Some(r) = state.regions.iter().find(|r| r.0 == *s) {
            camera = camera.with_region(region_of(r)?);
        }
        cameras.insert(*s, camera);
    }
    let poses: BTreeMap<u32, Pose> =
        state.poses.iter().map(|(i, bits)| Ok((*i, pose_from_bits(bits)?))).collect::<Result<_, String>>()?;
    if !poses.keys().copied().eq(rec.poses.iter().map(|(i, _)| *i)) {
        return Err("the exact poses are of other images".into());
    }
    Ok(Recon {
        cameras,
        component_of: poses.keys().map(|i| (*i, 0)).collect(),
        poses,
        references: vec![reference],
        points: rec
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
            .collect(),
        principal: Recon::principal_from(&rec.principal),
        focal: Recon::focal_from(&rec.focal),
    })
}

/// The valid region of a calibration copy in a stored growth state: its sensor, the bits of its
/// radius (hexadecimal) and why its search ended. A growth adjustment held at the edge of its
/// region searches the region again from the adjusted terms (a region update), so the region is
/// not the one of the start calibration: the state keeps it, and a chain cut anywhere grows as
/// the one-call engine does (pxc-b6wg: cut after every step, a small ring with points at the
/// image edges ended at another f).
pub type RegionRecord = (usize, String, String);

fn region_record(sensor: usize, r: Region) -> RegionRecord {
    let end = match r.end {
        RegionEnd::Covers => "covers",
        RegionEnd::ConditionFails => "condition_fails",
        RegionEnd::Domain => "domain",
        RegionEnd::WorkLimit => "work_limit",
    };
    (sensor, format!("{:016x}", r.radius.to_bits()), end.into())
}

fn region_of((sensor, radius, end): &RegionRecord) -> Result<Region, String> {
    let bad = || format!("sensor {sensor}: the region {radius:?} {end:?}");
    let radius = f64::from_bits(u64::from_str_radix(radius, 16).map_err(|_| bad())?);
    let end = match end.as_str() {
        "covers" => RegionEnd::Covers,
        "condition_fails" => RegionEnd::ConditionFails,
        "domain" => RegionEnd::Domain,
        "work_limit" => RegionEnd::WorkLimit,
        _ => return Err(bad()),
    };
    Ok(Region { radius, end })
}

/// What growth carries from one step to the next, in the stored form: each waiting image with
/// the identity of the inputs of its last try (hexadecimal) and its count of tries; the count
/// of oriented images at the last global adjustment; whether the last step was the
/// calibration release; the images whose pair-anchored pose the pose-validity rule undid
/// (never made again); the size from which the tries start anew (`anew_above`, when images were
/// refuted); the poses of the record by their bits; the valid region of each
/// calibration copy ([`RegionRecord`]); and the last revival of points
/// ([`Revival`]): each oriented image then with its identity (hexadecimal), and the tracks
/// (track index, component) whose triangulation failed then.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrowthState {
    pub waiting: Vec<(u32, Option<String>, u32)>,
    pub last_global: usize,
    pub released: bool,
    pub pair_undone: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anew_above: Option<usize>,
    pub poses: Vec<(u32, PoseBits)>,
    pub regions: Vec<RegionRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub revived: Vec<(u32, String)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refused: Vec<(u32, u32)>,
}

struct Waiting {
    last: Option<u64>,
    tries: u32,
}

struct Growth {
    waiting: BTreeMap<u32, Waiting>,
    last_global: usize,
    released: bool,
    pair_undone: BTreeSet<u32>,
    /// The tries start anew at the end of growth when the model has more images than this; `None`:
    /// no image was refuted ([`tries_anew`]).
    anew_above: Option<usize>,
    revival: Revival,
    /// Growth of a merged model ([`grow_left`]): only the new images and their neighbours are
    /// adjusted, and there is no calibration release (its last resort comes at once).
    local: bool,
}

impl Growth {
    fn begin(ctx: &Ctx<'_>, images: &BTreeSet<u32>, recon: &Recon, reasons: &BTreeMap<u32, String>) -> Self {
        let waiting = images
            .iter()
            .filter(|i| {
                !recon.poses.contains_key(i) && ctx.usable_sensor(**i).is_some() && !reasons.contains_key(i)
            })
            .map(|&i| (i, Waiting { last: None, tries: 0 }))
            .collect();
        Self {
            waiting,
            last_global: grown(ctx, recon),
            released: false,
            pair_undone: BTreeSet::new(),
            anew_above: None,
            revival: Revival::default(),
            local: false,
        }
    }

    fn state(&self, poses: Vec<(u32, PoseBits)>, regions: Vec<RegionRecord>) -> GrowthState {
        GrowthState {
            poses,
            regions,
            waiting: self
                .waiting
                .iter()
                .map(|(i, w)| (*i, w.last.map(|f| format!("{f:016x}")), w.tries))
                .collect(),
            last_global: self.last_global,
            released: self.released,
            pair_undone: self.pair_undone.iter().copied().collect(),
            anew_above: self.anew_above,
            revived: self.revival.seen.iter().map(|(i, f)| (*i, format!("{f:016x}"))).collect(),
            refused: self.revival.refused.iter().map(|&(t, c)| (t as u32, c as u32)).collect(),
        }
    }

    fn from_state(state: &GrowthState) -> Result<Self, String> {
        let mut waiting = BTreeMap::new();
        for (i, last, tries) in &state.waiting {
            let last = match last {
                None => None,
                Some(text) => Some(
                    u64::from_str_radix(text, 16).map_err(|_| format!("{text:?} is not a fingerprint"))?,
                ),
            };
            waiting.insert(*i, Waiting { last, tries: *tries });
        }
        let mut seen = BTreeMap::new();
        for (i, text) in &state.revived {
            let f = u64::from_str_radix(text, 16).map_err(|_| format!("{text:?} is not a fingerprint"))?;
            seen.insert(*i, f);
        }
        let refused: Vec<(usize, usize)> =
            state.refused.iter().map(|&(t, c)| (t as usize, c as usize)).collect();
        if !refused.is_sorted() {
            return Err("the refused tracks are not in order".into());
        }
        Ok(Self {
            waiting,
            last_global: state.last_global,
            released: state.released,
            pair_undone: state.pair_undone.iter().copied().collect(),
            anew_above: state.anew_above,
            revival: Revival { seen, refused },
            local: false,
        })
    }
}

/// One growth step: the points refused before it tried again, a try of each waiting image
/// whose inputs changed, the batch of new poses with its points and local adjustment, and a
/// global adjustment when the oriented count grew by the stated share. A step that finds no
/// pose is the calibration release, a global adjustment of all saved-free terms; a second such
/// step in a row ends growth. Gives whether growth ended (no more images can be added).
fn grow_step(
    ctx: &Ctx<'_>,
    recon: &mut Recon,
    reasons: &mut BTreeMap<u32, String>,
    g: &mut Growth,
    prior: &Prior,
    seed: u64,
) -> bool {
    let p = ctx.params;
    // Each step starts with the points refused before it, tested again on the adjusted state.
    revive_since(ctx, recon, &mut g.revival);
    // The tries of one step read the same state: their inputs, and then their poses, are made
    // side by side on the threads of the task.
    let state: &Recon = recon;
    let waiting: Vec<u32> = g.waiting.keys().copied().filter(|i| !state.poses.contains_key(i)).collect();
    let inputs: Vec<(Vec<PoseCorrespondence>, u64)> = waiting
        .par_iter()
        .map(|&i| {
            let (corr, ids) = correspondences(ctx, state, i);
            let sensor_bits =
                state.camera_of(ctx, i).map(|c| c.terms().to_array().map(f64::to_bits)).unwrap_or_default();
            let fp = fingerprint(
                ids.iter()
                    .zip(&corr)
                    .flat_map(|(id, c)| {
                        [u64::from(*id), c.point.x.to_bits(), c.point.y.to_bits(), c.point.z.to_bits()]
                    })
                    .chain(sensor_bits),
            );
            (corr, fp)
        })
        .collect();
    let mut tries: Vec<(u32, Vec<PoseCorrespondence>, u64)> = Vec::new();
    for (i, (corr, fp)) in waiting.into_iter().zip(inputs) {
        let Some(w) = g.waiting.get_mut(&i) else { continue };
        if w.last == Some(fp) {
            continue;
        }
        // Too few correspondences for absolute pose is no try: nothing is estimated, and an
        // image whose tracks get their points late would spend its tries before it could be
        // posed. On the reference's own phone-28 tracks IMG_5367 spent seven of its ten tries on
        // 0 to 13 correspondences (pxc-am3z).
        if corr.len() < p.min_pose_inliers {
            w.last = Some(fp);
            reasons.insert(i, format!("too_few_correspondences ({})", corr.len()));
            continue;
        }
        // The last calibration release always gets its retry pass (sparse §5.5 "Growth and
        // adjustment"), also for an image that spent its tries before it: one try more after the
        // release. On phone-28 at detection size 1/4, IMG_5367 spent its ten tries on 14
        // correspondences and had 80 after the release (pxc-ekec).
        if w.tries >= p.max_retries + u32::from(g.released) {
            // The image is left with that reason (and the reason of its last try).
            if !reasons.get(&i).is_some_and(|r| r.starts_with("retry_limit")) {
                let why = reasons
                    .get(&i)
                    .map_or_else(|| "retry_limit".to_string(), |r| format!("retry_limit (last: {r})"));
                reasons.insert(i, why);
            }
            continue;
        }
        w.tries += 1;
        w.last = Some(fp);
        tries.push((i, corr, mix_seed(&[seed, u64::from(i), u64::from(w.tries)])));
    }
    let length = if tries.is_empty() { 0.0 } else { state.length() };
    let poses: Vec<_> =
        tries.par_iter().map(|(i, corr, seed)| pose_of(ctx, state, *i, corr, length, *seed)).collect();
    let mut found: Vec<(u32, Pose, usize)> = Vec::new();
    for ((i, ..), pose) in tries.into_iter().zip(poses) {
        match pose {
            Ok((pose, n)) => found.push((i, pose, n)),
            Err(e) => {
                reasons.insert(i, e);
            }
        }
    }
    // A pose that the image's own verified pairs refute is no pose, and no spent try: it is asked
    // again when the calibration has moved.
    let mut refused = refuse_refuted(ctx, recon, &mut found, reasons);
    for f in &refused {
        if let Some(w) = g.waiting.get_mut(&f.0) {
            w.tries = w.tries.saturating_sub(1);
        }
    }
    let mut by_pair = BTreeSet::new();
    if found.is_empty() && g.released && p.pair_pose {
        // Growth by absolute pose has stalled after the release: the last resort is the
        // pair-anchored pose of the images that still wait with too few correspondences for
        // absolute pose (each pass adds or ends growth), and of those whose absolute pose had
        // its inliers bunched in a part of the image: the pair's matches cover the rest. In a
        // corridor the few tracks that reach a third photo end in one corner, and growth
        // stopped there (pxc-ezty). An image whose absolute pose failed on enough
        // correspondences in another way (ambiguous, too few inliers) keeps that reason.
        for &i in g.waiting.keys() {
            let bunched = reasons.get(&i).is_some_and(|r| r.contains("poor_inlier_spread"));
            if recon.poses.contains_key(&i)
                || (!bunched && correspondences(ctx, recon, i).0.len() >= p.min_pose_inliers)
            {
                continue;
            }
            // A pair pose that the pose-validity rule undid (its two-view points not allowed)
            // is not made again: the same pose would be undone, release after release.
            if g.pair_undone.contains(&i) {
                continue;
            }
            match pair_pose(ctx, recon, i) {
                Ok((pose, n)) => {
                    by_pair.insert(i);
                    found.push((i, pose, n));
                }
                Err(e) => {
                    if !bunched && !reasons.get(&i).is_some_and(|r| r.starts_with("retry_limit")) {
                        reasons.insert(i, e);
                    }
                }
            }
        }
    }
    if !by_pair.is_empty() {
        refused.extend(refuse_refuted(ctx, recon, &mut found, reasons));
    }
    if found.is_empty() && g.released && !refused.is_empty() {
        // Growth would end here. While its calibration has few images it can still be far off,
        // and then it bends right poses until their pairs refute them: they join, and are asked
        // again after the adjustments ([`drop_refuted`]).
        let trusted = recon.trusted_sensors(ctx);
        refused.retain(|f| ctx.image_sensor.get(&f.0).is_some_and(|s| !trusted.contains(s)));
        found = refused;
        // Such a join is a spent try: an image that the pairs refute each time after it joined
        // runs out of them, and growth ends.
        for f in &found {
            if let Some(w) = g.waiting.get_mut(&f.0) {
                w.tries += 1;
            }
        }
    }
    if found.is_empty() {
        if g.released {
            return !tries_anew(recon, g, reasons);
        }
        // The last calibration release: all saved-free terms, then a retry pass.
        g.released = true;
        if g.local {
            return false;
        }
        let terms = staged_terms(ctx, recon, true, prior);
        growth_adjust(ctx, recon, &terms);
        drop_refuted(ctx, recon, g, reasons);
        g.last_global = grown(ctx, recon);
        return false;
    }
    let best = found.iter().map(|f| f.2).max().unwrap_or(0) as f64;
    let floor = if best < 100.0 {
        (p.min_pose_inliers as f64).max(0.75 * best)
    } else {
        1000f64.min(best / 2.0 + 25.0)
    };
    let mut added = BTreeSet::new();
    for (i, pose, n) in found {
        if n as f64 >= floor {
            recon.poses.insert(i, pose);
            recon.component_of.insert(i, 0);
            reasons.remove(&i);
            added.insert(i);
        } else {
            // A valid pose that the batch rule leaves for a later round is no spent try: the
            // image waits for the retry (sparse §5.5 "Adding images"). On the reference's own
            // phone-28 tracks IMG_5367's try after the release had 22 inliers against the
            // round's floor of 30, and it had no try left (pxc-am3z).
            if let Some(w) = g.waiting.get_mut(&i) {
                w.tries = w.tries.saturating_sub(1);
            }
            reasons.insert(i, format!("below_batch_floor ({n} of {floor:.0})"));
        }
    }
    attach(ctx, recon, &added);
    local_adjust(ctx, recon, &added);
    for i in added {
        if let Err(e) = recon.pose_valid(ctx, i) {
            recon.remove_image(i);
            reasons.insert(i, format!("pose_invalid_after_filtering: {e}"));
            if by_pair.contains(&i) {
                g.pair_undone.insert(i);
            }
        }
    }
    if !g.local && grown(ctx, recon) as f64 >= (1.0 + p.global_growth_share) * g.last_global as f64 {
        let terms = staged_terms(ctx, recon, g.released, prior);
        growth_adjust(ctx, recon, &terms);
        drop_refuted(ctx, recon, g, reasons);
        g.last_global = grown(ctx, recon);
    }
    g.released = false;
    false
}

/// Takes out of `found` (image, pose, inliers) the poses that the image's own verified pairs
/// with the oriented images refute ([`Recon::pairs_refute`]), and returns them. The
/// correspondences that such a pose fits are few of those that the image shares with its
/// neighbours (near a plane its mirrored solution fits them), and each image that joins on it
/// brings more: on relief (pxc-kqne6) 4 of 11 copies of a set held up to 19 wrong cameras of 46.
fn refuse_refuted(
    ctx: &Ctx<'_>,
    recon: &Recon,
    found: &mut Vec<(u32, Pose, usize)>,
    reasons: &mut BTreeMap<u32, String>,
) -> Vec<(u32, Pose, usize)> {
    if found.is_empty() {
        return Vec::new();
    }
    let mut pairs_of: BTreeMap<u32, Vec<&PairIn>> = found.iter().map(|f| (f.0, Vec::new())).collect();
    for pair in &ctx.input.pairs {
        for i in [pair.a, pair.b] {
            if let Some(list) = pairs_of.get_mut(&i) {
                list.push(pair);
            }
        }
    }
    let verdicts: Vec<Option<(usize, usize)>> = found
        .par_iter()
        .map(|(i, pose, _)| recon.pairs_refute(ctx, pairs_of.get(i).map_or(&[], Vec::as_slice), *i, pose))
        .collect();
    let (mut agreed, mut refused) = (Vec::new(), Vec::new());
    for (f, verdict) in found.drain(..).zip(verdicts) {
        match verdict {
            Some((against, asked)) => {
                reasons.insert(f.0, format!("refuted_by_pairs ({against} of {asked})"));
                refused.push(f);
            }
            None => agreed.push(f),
        }
    }
    *found = agreed;
    refused
}

/// Where growth would end, when images left it because their pairs refuted them
/// ([`drop_refuted`]): the images that still wait get all their tries again, on the model without
/// the wrong images and with its calibration settled. Again only when the model has more images
/// than at the last time, so growth ends. Gives whether there is something to try. On a shoe of 66
/// photos growth ended at 60 with six right images out of tries; all six join this way.
fn tries_anew(recon: &Recon, g: &mut Growth, reasons: &mut BTreeMap<u32, String>) -> bool {
    if g.anew_above.is_none_or(|n| recon.poses.len() <= n) {
        return false;
    }
    g.anew_above = Some(recon.poses.len());
    let mut any = false;
    for (i, w) in g.waiting.iter_mut().filter(|(i, _)| !recon.poses.contains_key(i)) {
        *w = Waiting { last: None, tries: 0 };
        // The reason of a spent image would stand before that of its new tries.
        if reasons.get(i).is_some_and(|r| r.starts_with("retry_limit")) {
            reasons.remove(i);
        }
        any = true;
    }
    g.released &= !any;
    any
}

/// After an adjustment that frees the calibration: the images whose verified pairs refute their
/// poses ([`Recon::refuted_groups`]) lose them and wait again. An image that joined while the
/// focal length was still far off could not be judged then, and one wrong image brings others in.
/// Each new try counts, so an image that stays wrong leaves growth at its last try; a pose from a
/// pair is not made again. Many of the tries before this were made against the points of the wrong
/// images, so they start anew once when growth would end ([`tries_anew`]).
fn drop_refuted(ctx: &Ctx<'_>, recon: &mut Recon, g: &mut Growth, reasons: &mut BTreeMap<u32, String>) {
    let refuted = recon.refuted_groups(ctx, Some(&recon.trusted_sensors(ctx)));
    if refuted.is_empty() {
        return;
    }
    for group in refuted {
        for &i in &group.images {
            recon.remove_image(i);
            reasons.insert(i, group.reason());
            g.pair_undone.insert(i);
            g.waiting.entry(i).or_insert(Waiting { last: None, tries: 0 });
        }
    }
    g.anew_above.get_or_insert(0);
    recon.prune_points();
    crate::end::fix_references(recon, reasons);
}

/// The growth of a merged model on `left`, the images that no sub-model posed (plans/fv/sparse.md
/// §5.5 "Images that no sub-model posed"): the growth steps of the incremental engine, each new image
/// adjusted with its neighbours only (the end sequence that follows adjusts the whole model).
/// Gives the reason of each image that stays without a pose.
pub(crate) fn grow_left(
    ctx: &Ctx<'_>,
    recon: &mut Recon,
    left: &BTreeSet<u32>,
    seed: u64,
) -> BTreeMap<u32, String> {
    let mut reasons = BTreeMap::new();
    let mut growth = Growth { local: true, ..Growth::begin(ctx, left, recon, &reasons) };
    while !grow_step(ctx, recon, &mut reasons, &mut growth, &Prior::default(), seed) {}
    reasons
}

/// A point of the state, for records.
pub fn point_record(p: &Point) -> ([f64; 3], Vec<u32>) {
    ([p.x.x, p.x.y, p.x.z], p.active.iter().copied().collect())
}
