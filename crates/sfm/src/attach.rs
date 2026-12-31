//! Images with no calibration start (plans/fv/sparse.md §5.5 "Images with no calibration
//! start" and the Incremental row; row M1-06).
//!
//! An image of a sensor with no focal length (the match stage's search gave none) is in no
//! verified pair. Its candidate matches to the selected tracks of images with a start
//! ([`crate::WaitingIn`]) give pose hypotheses only; they join no track before the pose passes.
//! After the reconstruction, on the parts after the link decision, each such image is tried
//! against the points of each part:
//!
//! 1. **Correspondences:** each candidate match whose track has a point in the part that is
//!    evidence (switched on, two or more active observations, the triangulation angle of a new
//!    point), each (location, track) once.
//! 2. **P4Pf** in RANSAC ([`parallaxcraft_geometry::focal::estimate`]), only under its
//!    assumptions: a frame sensor whose start has no distortion and b1 = b2 = 0, the principal
//!    point at its stated place; else the image stays not oriented (`p4pf_assumptions`). The
//!    single solution is refined on its inliers, pose and f with the points held: the trial
//!    adjustment of the sensor. Its focal length lies in a stated range of fields of view.
//! 3. **Checked again with that calibration:** the pose-validity rule of growth (absolute pose
//!    on unit rays, single, conditioned, inliers spread over the image) on the same
//!    correspondences, under the start with the trial f; it must agree with the P4Pf pose within
//!    the margins of one solution, and its inliers must lie on N_min distinct tracks.
//! 4. **Attachment:** a pose that passes in exactly one part attaches the image to it. Its
//!    inliers join their tracks (a location, or a track, in two inliers joins neither), the
//!    sensor starts from the median f of its attached images, and the adjustment of the group
//!    then frees the sensor's terms by their states: the recovered f is only a start, never a
//!    user value or a fixed term. A pose that passes in two or more parts attaches to none
//!    (`several_parts`: the component-merge rules apply).
//!
//! Choices where the plan gives no number or form (pxc-dt93): the trial runs once, in the link
//! task on the parts after the joins (the one decision round of these proposals; the link task
//! reads every part, as the coordinator does); candidate matches that reach no point of the part
//! join nothing in this step; the focal range is the diagonal field of view
//! [`NoStartParams::field_deg`].

use std::collections::BTreeMap;

use nalgebra::Vector2;
use parallaxcraft_camera::Camera;
use parallaxcraft_geometry::absolute::PoseCorrespondence;
use parallaxcraft_geometry::focal::{self, FocalCorrespondence, FocalOutcome, FocalParams};
use parallaxcraft_geometry::sample::mix_seed;
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use serde::{Deserialize, Serialize};

use crate::ReconRecord;
use crate::grow::checked_pose;
use crate::input::{ObsIn, SensorIn, SensorStart, SfmInput, WaitingIn};
use crate::model::{Ctx, Recon, camera_ray};
use crate::params::Params;

/// The seed of the trials, mixed with the image and the part.
const SEED: u64 = 0x7034_7066;

/// The stated values of the trial.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoStartParams {
    /// A minimal P4Pf solution with `|f_x ÷ f_y − 1|` above this breaks the square-pixel
    /// assumption.
    pub max_aspect_error: f64,
    /// The plausible diagonal fields of view of the focal length, degrees: the frame range of
    /// the match stage's search (40° to 160°, plans/fv/sparse.md §5.1) widened to its whole
    /// domain in steps of 30°.
    pub field_deg: [f64; 2],
    /// Two P4Pf hypotheses are one solution when, besides the pose margins of growth, their
    /// focal lengths differ by less than this share.
    pub distinct_focal: f64,
}

impl Default for NoStartParams {
    fn default() -> Self {
        Self { max_aspect_error: 0.2, field_deg: [10.0, 170.0], distinct_focal: 0.1 }
    }
}

/// The trial of one image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttachRecord {
    pub image: u32,
    /// The part it joined, numbered as the parts after the link decision; none: not oriented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<u32>,
    /// The parts where its pose passed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passed: Vec<u32>,
    /// Of the part it joined, else of the part that reached the most: its correspondences, and
    /// the observations that joined tracks.
    pub correspondences: u32,
    pub joined: u32,
    /// The focal length of its pose, pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal: Option<f64>,
    /// Why it stays not oriented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A pose that passed in one part: the pose, its focal length, and the candidate matches (as
/// indices of [`WaitingIn::matches`]) that join tracks.
struct Trial {
    pose: Pose,
    focal: f64,
    correspondences: usize,
    joins: Vec<usize>,
}

/// Why P4Pf does not apply to a sensor (sparse §5.5 Incremental row).
fn assumptions(sensor: &SensorIn) -> Result<(), &'static str> {
    if sensor.model != CameraModelKind::Frame {
        return Err("p4pf_assumptions: not a frame sensor");
    }
    let t = &sensor.terms;
    if [t.k1, t.k2, t.k3, t.k4, t.p1, t.p2, t.p3, t.p4].iter().any(|v| *v != 0.0) {
        return Err("p4pf_assumptions: a start with distortion");
    }
    if t.b1 != 0.0 || t.b2 != 0.0 {
        return Err("p4pf_assumptions: a start with affinity or skew");
    }
    if !(t.cx.is_finite() && t.cy.is_finite()) {
        return Err("p4pf_assumptions: no principal point");
    }
    Ok(())
}

/// The trial of image `w` (sensor `s`) in one part: `Err` with the count of correspondences
/// and the reason.
fn trial(ctx: &Ctx<'_>, part: &Recon, w: &WaitingIn, s: usize, seed: u64) -> Result<Trial, (usize, String)> {
    let p = ctx.params;
    let sensor = &ctx.input.sensors[s];
    let (width, height) = (f64::from(sensor.width), f64::from(sensor.height));
    let principal = Vector2::new(width / 2.0 - 0.5 + sensor.terms.cx, height / 2.0 - 0.5 + sensor.terms.cy);
    let mut corr: Vec<FocalCorrespondence> = Vec::new();
    let mut index: Vec<usize> = Vec::new();
    let min_angle = p.point_min_angle_deg.to_radians();
    for (n, m) in w.matches.iter().enumerate() {
        let key = (m.track, 0);
        let Some(point) = part.points.get(&key).filter(|q| q.on && q.active.len() >= 2) else { continue };
        if !part.point_angle(ctx, key).is_some_and(|a| a >= min_angle) {
            continue;
        }
        corr.push(FocalCorrespondence {
            pixel: Vector2::new(m.pixel[0], m.pixel[1]) - principal,
            point: point.x,
        });
        index.push(n);
    }
    let count = corr.len();
    if count < p.min_pose_inliers {
        return Err((count, format!("too_few_correspondences ({count})")));
    }
    let length = part.length();
    let half_diagonal = 0.5 * width.hypot(height);
    let [narrow, wide] = p.no_start.field_deg.map(|a| half_diagonal / (0.5 * a).to_radians().tan());
    let params = FocalParams {
        threshold_px: p.pose_threshold_share * 0.5 * (width + height),
        max_iterations: p.pose_max_iterations,
        confidence: p.pose_confidence,
        seed,
        min_inliers: p.min_pose_inliers,
        max_aspect_error: p.no_start.max_aspect_error,
        focal_range: (wide.min(narrow), wide.max(narrow)),
        distinct_rotation: p.distinct_rotation_deg.to_radians(),
        distinct_centre: p.distinct_centre_share * length.max(1e-9),
        distinct_focal: p.no_start.distinct_focal,
        ambiguity_support_share: p.ambiguity_support_share,
        ambiguity_rms_ratio: p.ambiguity_rms_ratio,
    };
    let h = match focal::estimate(&corr, &params) {
        FocalOutcome::Single(h) => h,
        FocalOutcome::Ambiguous { .. } => return Err((count, "p4pf: ambiguous_pose".into())),
        FocalOutcome::NoPose { reason, best_support } => {
            return Err((count, format!("p4pf: {reason} ({best_support})")));
        }
    };
    if h.condition < p.pose_min_condition {
        return Err((count, "p4pf: ill_conditioned_pose".into()));
    }
    // Checked again under the start with the trial focal length.
    let terms = FrameTerms { f: h.focal, ..sensor.terms };
    let camera = Camera::new(sensor.model, sensor.width, sensor.height, terms)
        .map_err(|e| (count, format!("calibration_not_usable: {e}")))?;
    let mut rays: Vec<PoseCorrespondence> = Vec::with_capacity(count);
    let mut ray_index: Vec<usize> = Vec::with_capacity(count);
    for (c, &n) in corr.iter().zip(&index) {
        let pixel = Vector2::new(w.matches[n].pixel[0], w.matches[n].pixel[1]);
        if let Some(ray) = camera_ray(&camera, &pixel) {
            rays.push(PoseCorrespondence { ray, pixel, point: c.point });
            ray_index.push(n);
        }
    }
    let (pose, inliers) = checked_pose(ctx, &camera, s, &rays, length, mix_seed(&[seed, 1]), None)
        .map_err(|why| (count, format!("check: {why}")))?;
    if pose.rotation.angle_to(&h.pose.rotation) > params.distinct_rotation
        || (pose.centre() - h.pose.centre()).norm() > params.distinct_centre
    {
        return Err((count, "check: another pose than p4pf".into()));
    }
    // A location or a track in two inliers joins neither.
    let inliers: Vec<usize> = inliers.into_iter().filter_map(|i| ray_index.get(i).copied()).collect();
    let mut locations: BTreeMap<u32, usize> = BTreeMap::new();
    let mut tracks: BTreeMap<u32, usize> = BTreeMap::new();
    for &n in &inliers {
        *locations.entry(w.matches[n].location).or_default() += 1;
        *tracks.entry(w.matches[n].track).or_default() += 1;
    }
    let joins: Vec<usize> = inliers
        .into_iter()
        .filter(|&n| locations[&w.matches[n].location] == 1 && tracks[&w.matches[n].track] == 1)
        .collect();
    if joins.len() < p.min_pose_inliers {
        return Err((count, format!("check: too_few_distinct_tracks ({})", joins.len())));
    }
    Ok(Trial { pose, focal: h.focal, correspondences: count, joins })
}

/// Tries the waiting images of `input` on `parts` (the parts after the link decision) and
/// attaches those whose pose passes in exactly one part: their pose, their sensor's start, and
/// their observations go into `parts` and the tracks of `input`. `input.waiting` is emptied: the
/// decision is made. One record for each waiting image, in its order.
pub fn attach(input: &mut SfmInput, params: &Params, parts: &mut [ReconRecord]) -> Vec<AttachRecord> {
    let waiting = std::mem::take(&mut input.waiting);
    if waiting.is_empty() {
        return Vec::new();
    }
    let mut records = Vec::with_capacity(waiting.len());
    let mut taken: Vec<(usize, usize, usize, Trial)> = Vec::new();
    {
        let ctx = Ctx::new(input, params);
        let states: Vec<Option<Recon>> = parts.iter().map(|r| r.recon(input)).collect();
        for (n, w) in waiting.iter().enumerate() {
            let mut record = AttachRecord {
                image: w.image,
                part: None,
                passed: vec![],
                correspondences: 0,
                joined: 0,
                focal: None,
                reason: None,
            };
            let sensor = ctx.image_sensor.get(&w.image).copied();
            let applies = match sensor {
                Some(s) => assumptions(&input.sensors[s]).map(|()| s),
                None => Err("no_sensor"),
            };
            let s = match applies {
                Ok(s) => s,
                Err(why) => {
                    record.reason = Some(why.into());
                    records.push(record);
                    continue;
                }
            };
            let mut passed: Vec<(usize, Trial)> = Vec::new();
            let mut best: Option<(usize, String)> = None;
            for (k, state) in states.iter().enumerate() {
                let Some(state) = state else { continue };
                let seed = mix_seed(&[SEED, u64::from(w.image), parts[k].seed()]);
                match trial(&ctx, state, w, s, seed) {
                    Ok(t) => passed.push((k, t)),
                    Err((count, why)) => {
                        if best.as_ref().is_none_or(|(c, _)| count > *c) {
                            best = Some((count, why));
                        }
                    }
                }
            }
            record.passed = passed.iter().map(|(k, _)| *k as u32).collect();
            match passed.len() {
                1 => {
                    if let Some((k, t)) = passed.pop() {
                        record.part = Some(k as u32);
                        record.focal = Some(t.focal);
                        record.correspondences = t.correspondences as u32;
                        record.joined = t.joins.len() as u32;
                        taken.push((n, k, s, t));
                    }
                }
                0 => {
                    let (count, why) = best.unwrap_or((0, "no_part_reached".into()));
                    record.correspondences = count as u32;
                    record.reason = Some(why);
                }
                _ => record.reason = Some("several_parts".into()),
            }
            records.push(record);
        }
    }
    if taken.is_empty() {
        return records;
    }
    let start = start_sensors(input, &records);
    let track_at: BTreeMap<u32, usize> = input.tracks.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
    for (n, k, s, t) in &taken {
        let w = &waiting[*n];
        let part = &mut parts[*k];
        let point_at: BTreeMap<u32, usize> = part
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.component == 0)
            .map(|(q, p)| (p.track, q))
            .collect();
        for &m in &t.joins {
            let m = &w.matches[m];
            if let Some(&q) = point_at.get(&m.track) {
                insert_sorted(&mut part.points[q].active, w.image);
            }
            if let Some(&ti) = track_at.get(&m.track) {
                let track = &mut input.tracks[ti];
                track.obs.push(ObsIn {
                    image: w.image,
                    pixel: m.pixel,
                    scale: m.scale,
                    location: m.location,
                    added: true,
                });
                track.obs.sort_by_key(|o| o.image);
            }
        }
        insert_sorted(&mut part.images, w.image);
        part.poses.push((w.image, t.pose));
        part.poses.sort_by_key(|(i, _)| *i);
        if !part.sensors.iter().any(|(x, _)| x == s) {
            part.sensors.push((*s, start[s]));
            part.sensors.sort_by_key(|(x, _)| *x);
        }
        part.not_oriented.retain(|(i, _)| *i != w.image);
    }
    records
}

/// Gives each sensor of attached images its start: the median focal length of those images.
/// Gives the starts.
pub(crate) fn start_sensors(input: &mut SfmInput, records: &[AttachRecord]) -> BTreeMap<usize, FrameTerms> {
    let sensor_of: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
    let mut focals: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for r in records.iter().filter(|r| r.part.is_some()) {
        if let (Some(s), Some(f)) = (sensor_of.get(&r.image), r.focal) {
            focals.entry(*s).or_default().push(f);
        }
    }
    let mut out = BTreeMap::new();
    for (s, mut f) in focals {
        f.sort_by(f64::total_cmp);
        let sensor = &mut input.sensors[s];
        sensor.terms.f = f[f.len() / 2];
        sensor.start = SensorStart::Usable;
        out.insert(s, sensor.terms);
    }
    out
}

pub(crate) fn insert_sorted(list: &mut Vec<u32>, v: u32) {
    if let Err(at) = list.binary_search(&v) {
        list.insert(at, v);
    }
}

/// The not-oriented reason of each tried image: none when it joined a part, else its sensor's
/// reason for having no focal length and why the trial failed.
pub fn reasons(input: &SfmInput, records: &[AttachRecord]) -> Vec<(u32, Option<String>)> {
    let sensor_of: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
    records
        .iter()
        .map(|r| {
            let why = r.part.is_none().then(|| {
                let start =
                    match sensor_of.get(&r.image).and_then(|&s| input.sensors.get(s)).map(|s| &s.start) {
                        Some(SensorStart::NoFocalLength { reason }) => reason.as_str(),
                        _ => "",
                    };
                format!("no_focal_length: {start}; {}", r.reason.as_deref().unwrap_or("not attached"))
            });
            (r.image, why)
        })
        .collect()
}
