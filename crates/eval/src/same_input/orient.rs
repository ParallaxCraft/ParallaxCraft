//! C3 alone on the reference's own tie points of `phone-28` (bead pxc-2dhy): it separates the
//! orientation's share of the C2+C3 gap from matching's.
//!
//! The reference's tracks (its key points with a track: the x, y and size it stores, in
//! full-photo pixels) become our C2's output forms: one key point per projection, at its
//! position less half a pixel (its pixel centres are at +0.5, ours at 0: the frame model's
//! equations are the same, [`super`]), its size as the feature scale. Each photo pair's shared
//! tracks are the candidates of our verification, which gives the pair's relative-pose
//! hypotheses (C3 needs a verified pair to start and to join the view graph). Then the method of
//! C3 runs on the plan of our inventory (its start calibrations), with the stage's seed. Rows:
//!
//! - `c03`: on the reference's tracks as they are (only the pair hypotheses are ours);
//! - `c03 verified`: on the tracks of our verification's inliers ([`tracks::build`]): what our
//!   per-pair check removes;
//! - `c03 verified widest`: the same with the inlier ladder off (the inliers at θ₀);
//! - `c02+c03 <size>`: our own C2 and C3 through the stage harness, at the reference's
//!   detection size 1/4 and at our default 1/2 (part 2 of the bead).
//!
//! Each row gives the oriented photos, the tie points and their projections, the share of
//! two-view points, the reprojection RMS in pixels and in feature scales, f, the camera centres
//! (shares of the largest distance between the compared reference centres) and rotations
//! against the reference's after one similarity fit, the photo pairs sharing at least 50 and 100
//! tie points, and per photo the valid projections and the depth-neighbour candidates of C5's
//! rule (at least 50 shared tie points and a tenth of the photo's best pair).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use nalgebra::{Vector2, Vector3};
use parallaxcraft_artifact::matches::{CandidateMatch, KeyPoint, SupportKind as MatchSupport, VerifyOutcome};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_match::{tracks, verify};
use parallaxcraft_pipeline::stages::c01_ingest::Inventory;
use parallaxcraft_pipeline::stages::c03_orient::{self, LinkTrack, Links};
use parallaxcraft_sfm::SupportKind;
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_types::{ContentHash, ImageId, Pose};
use rayon::prelude::*;

use super::{Reference, Report, Row, err, pose_of, published};
use crate::align::{CameraPair, align};
use crate::manifest::{AlignmentSpec, Datum, FitFamily};

/// C5's neighbour rule (`parallaxcraft_mvs` plan defaults): at least this many shared tie
/// points, and at least this share of the photo's best pair.
const NEIGHBOUR_MIN_SHARED: usize = 50;
const NEIGHBOUR_MIN_SHARE: f64 = 0.1;

/// A photo of the reference with its key points in our forms.
struct Photo {
    image: ImageId,
    label: String,
    width: u32,
    height: u32,
    /// Our start calibration (the inventory's).
    start: Camera,
    keys: Vec<KeyPoint>,
}

/// An orientation reduced to what the rows compare: poses by photo label (of the largest
/// component), the tie points as their support sets (photo indices into `labels`), and the
/// residuals.
#[derive(Default)]
struct Oriented {
    labels: Vec<String>,
    poses: BTreeMap<String, Pose>,
    points: Vec<Vec<usize>>,
    components: usize,
    rms_px: f64,
    rms_scale: f64,
    f: Option<f64>,
    /// The photos not oriented, with the method's reason.
    not_oriented: Vec<String>,
}

impl Oriented {
    fn index(&mut self, label: &str) -> usize {
        match self.labels.iter().position(|l| l == label) {
            Some(k) => k,
            None => {
                self.labels.push(label.to_string());
                self.labels.len() - 1
            }
        }
    }

    /// Shared tie points per photo pair (labels, a < b).
    fn shared(&self) -> BTreeMap<(String, String), usize> {
        let mut out = BTreeMap::new();
        for s in &self.points {
            for (k, a) in s.iter().enumerate() {
                for b in &s[k + 1..] {
                    let (x, y) = (&self.labels[*a], &self.labels[*b]);
                    let key = if x < y { (x.clone(), y.clone()) } else { (y.clone(), x.clone()) };
                    *out.entry(key).or_insert(0) += 1;
                }
            }
        }
        out
    }

    /// The values of a row: totals, pairs, and per photo.
    fn put(&self, values: &mut BTreeMap<String, f64>) {
        let projections: usize = self.points.iter().map(Vec::len).sum();
        let two_view = self.points.iter().filter(|s| s.len() == 2).count();
        values.insert("oriented".into(), self.poses.len() as f64);
        values.insert("components".into(), self.components as f64);
        values.insert("tie_points".into(), self.points.len() as f64);
        values.insert("projections".into(), projections as f64);
        values.insert("two_view_share".into(), two_view as f64 / self.points.len().max(1) as f64);
        values.insert("rms_px".into(), self.rms_px);
        values.insert("rms_scale".into(), self.rms_scale);
        if let Some(f) = self.f {
            values.insert("f_px".into(), f);
        }
        let shared = self.shared();
        values.insert("pairs_sharing".into(), shared.len() as f64);
        values.insert("pairs_50".into(), shared.values().filter(|n| **n >= 50).count() as f64);
        values.insert("pairs_100".into(), shared.values().filter(|n| **n >= 100).count() as f64);
        let mut per: BTreeMap<&str, (usize, Vec<usize>)> = BTreeMap::new();
        for s in &self.points {
            for k in s {
                per.entry(self.labels[*k].as_str()).or_default().0 += 1;
            }
        }
        for ((a, b), n) in &shared {
            per.entry(a.as_str()).or_default().1.push(*n);
            per.entry(b.as_str()).or_default().1.push(*n);
        }
        let mut weak = 0;
        for (label, (valid, pairs)) in per {
            let best = pairs.iter().copied().max().unwrap_or(0);
            let neighbours = pairs
                .iter()
                .filter(|n| **n >= NEIGHBOUR_MIN_SHARED && **n as f64 >= NEIGHBOUR_MIN_SHARE * best as f64)
                .count();
            weak += usize::from(self.poses.contains_key(label) && neighbours < 3);
            values.insert(format!("photo {label} valid_projections"), valid as f64);
            values.insert(format!("photo {label} neighbour_candidates"), neighbours as f64);
        }
        values.insert("photos_below_3_neighbours".into(), weak as f64);
    }
}

/// The reference's orientation in the same form: its posed cameras, its valid tie points with
/// the posed cameras that observe their track, and its residuals through our frame model (the
/// reader check of the pixel origin: the mean residual is near 0 with the half-pixel shift).
fn reference_oriented(r: &Reference, photos: &[&Photo], report: &mut Report) -> Oriented {
    let mut o = Oriented { components: r.ties.points.len(), ..Oriented::default() };
    let mut cameras: BTreeMap<u32, (usize, Pose, Camera)> = BTreeMap::new();
    for cam in r.chunk.cameras.iter().filter(|c| c.enabled) {
        let (Some(t), Some(photo)) = (&cam.transform, photos.iter().find(|p| p.label == cam.label)) else {
            continue;
        };
        let Some(cal) = r.chunk.sensor(cam.sensor_id).and_then(|s| s.calibration.as_ref()) else { continue };
        let t2 = |n: &str| cal.term(n);
        let terms = FrameTerms {
            f: t2("f"),
            cx: t2("cx"),
            cy: t2("cy"),
            k1: t2("k1"),
            k2: t2("k2"),
            k3: t2("k3"),
            k4: t2("k4"),
            p1: t2("p1"),
            p2: t2("p2"),
            b1: t2("b1"),
            b2: t2("b2"),
            ..FrameTerms::default()
        };
        o.f = Some(terms.f);
        let Ok(camera) = Camera::new(Default::default(), photo.width, photo.height, terms) else { continue };
        let pose = pose_of(t);
        let k = o.index(&cam.label);
        o.poses.insert(cam.label.clone(), pose);
        cameras.insert(cam.id, (k, pose, camera));
    }
    let positions: BTreeMap<u32, [f64; 3]> =
        r.ties.points.values().flatten().map(|p| (p.track, p.position)).collect();
    let mut support: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let (mut sum2, mut sum2s, mut n, mut dx, mut dy) = (0.0, 0.0, 0usize, 0.0, 0.0);
    for (id, projections) in &r.ties.projections {
        let Some((k, pose, camera)) = cameras.get(id) else { continue };
        for p in projections {
            let Some(x) = p.track.and_then(|t| positions.get(&t).map(|x| (t, x))) else { continue };
            support.entry(x.0).or_default().push(*k);
            let local = pose.rotation * Vector3::from(*x.1) + pose.translation;
            if let Projection::InRaster(u) | Projection::OutsideRaster(u) = camera.project(&local) {
                let d = Vector2::new(u.x - (p.xy[0] - 0.5), u.y - (p.xy[1] - 0.5));
                sum2 += d.norm_squared();
                sum2s += d.norm_squared() / (p.size * p.size).max(f64::MIN_POSITIVE);
                dx += d.x;
                dy += d.y;
                n += 1;
            }
        }
    }
    let n = n.max(1) as f64;
    o.rms_px = (sum2 / n).sqrt();
    o.rms_scale = (sum2s / n).sqrt();
    report.reader.insert("tie_residual_mean_dx_px".into(), dx / n);
    report.reader.insert("tie_residual_mean_dy_px".into(), dy / n);
    o.points = support.into_values().filter(|s| s.len() >= 2).collect();
    o
}

/// The camera errors after one similarity fit, centres in the reference's units.
struct PoseErrors {
    centre_rms: f64,
    centre_mean: f64,
    centre_max: f64,
    rotation_rms_deg: f64,
    rotation_max_deg: f64,
    compared: usize,
    /// The largest distance between the compared reference centres.
    size: f64,
    /// Per photo: centre error and rotation error in degrees.
    per_photo: Vec<(String, f64, f64)>,
}

fn pose_errors(
    reference: &BTreeMap<String, Pose>,
    ours: &BTreeMap<String, Pose>,
) -> Result<PoseErrors, String> {
    let spec = AlignmentSpec {
        datum: Datum::Free,
        fit: FitFamily::Similarity,
        anchors: Vec::new(),
        conditioning_limit: 1e-3,
        min_cameras: 3,
    };
    let pairs: Vec<CameraPair> = reference
        .iter()
        .map(|(label, truth)| CameraPair {
            label: label.clone(),
            truth: *truth,
            result: ours.get(label).copied(),
            weight: 1.0,
        })
        .collect();
    let a = align(&pairs, &spec).map_err(err)?;
    let used: Vec<(Pose, crate::align::CameraError)> = pairs
        .iter()
        .filter_map(|p| p.result.as_ref().map(|r| (p.truth, a.camera_error(&p.truth, r))))
        .collect();
    let per_photo = pairs
        .iter()
        .filter_map(|p| {
            let e = a.camera_error(&p.truth, p.result.as_ref()?);
            Some((p.label.clone(), e.centre, e.rotation.to_degrees()))
        })
        .collect();
    let n = used.len().max(1) as f64;
    let size = used
        .iter()
        .flat_map(|(x, _)| used.iter().map(move |(y, _)| (x.centre() - y.centre()).norm()))
        .fold(0.0, f64::max);
    let rms = |f: &dyn Fn(&crate::align::CameraError) -> f64| {
        (used.iter().map(|(_, e)| f(e) * f(e)).sum::<f64>() / n).sqrt()
    };
    let max =
        |f: &dyn Fn(&crate::align::CameraError) -> f64| used.iter().map(|(_, e)| f(e)).fold(0.0, f64::max);
    Ok(PoseErrors {
        centre_rms: rms(&|e| e.centre),
        centre_mean: used.iter().map(|(_, e)| e.centre).sum::<f64>() / n,
        centre_max: max(&|e| e.centre),
        rotation_rms_deg: rms(&|e| e.rotation.to_degrees()),
        rotation_max_deg: max(&|e| e.rotation.to_degrees()),
        compared: used.len(),
        size,
        per_photo,
    })
}

/// A row of an orientation against the reference's.
fn row_of(stage: &str, input: &str, ours: &Oriented, reference: &Oriented, secs: f64) -> Row {
    let mut row = Row { stage: stage.into(), input: input.into(), seconds: Some(secs), ..Row::default() };
    ours.put(&mut row.ours);
    reference.put(&mut row.reference);
    match pose_errors(&reference.poses, &ours.poses) {
        Ok(e) => {
            let size = e.size.max(f64::MIN_POSITIVE);
            row.ours.insert("centre_rms_share".into(), e.centre_rms / size);
            row.ours.insert("centre_max_share".into(), e.centre_max / size);
            row.ours.insert("rotation_rms_deg".into(), e.rotation_rms_deg);
            row.ours.insert("rotation_max_deg".into(), e.rotation_max_deg);
            row.ours.insert("cameras_compared".into(), e.compared as f64);
            for (label, centre, rotation) in &e.per_photo {
                row.ours.insert(format!("photo {label} centre_share"), centre / size);
                row.ours.insert(format!("photo {label} rotation_deg"), *rotation);
            }
        }
        Err(e) => row.notes.push(format!("pose comparison: {e}")),
    }
    let missing: Vec<&str> =
        reference.poses.keys().filter(|l| !ours.poses.contains_key(*l)).map(String::as_str).collect();
    let extra: Vec<&str> =
        ours.poses.keys().filter(|l| !reference.poses.contains_key(*l)).map(String::as_str).collect();
    row.notes.push(format!(
        "not oriented, the reference oriented: {missing:?}; oriented, the reference did not: {extra:?}"
    ));
    row.notes.extend(ours.not_oriented.iter().cloned());
    row
}

/// The photos of the reference's tracks in our forms, by reference camera id.
fn photos(r: &Reference, inventory: &Inventory) -> Result<BTreeMap<u32, Photo>, String> {
    let mut out = BTreeMap::new();
    for cam in r.chunk.cameras.iter().filter(|c| c.enabled) {
        let Some(projections) = r.ties.projections.get(&cam.id) else { continue };
        let record = inventory
            .images
            .iter()
            .find(|i| {
                Path::new(&i.source.path).file_stem().and_then(|s| s.to_str()) == Some(cam.label.as_str())
            })
            .ok_or_else(|| format!("no photo for camera {}", cam.label))?;
        let sensor = inventory.sensor(record.sensor).ok_or("a photo of no sensor")?;
        let (width, height) = (record.content.width, record.content.height);
        let start = Camera::new(sensor.sensor.model, width, height, sensor.sensor.terms).map_err(err)?;
        let keys = projections
            .iter()
            .filter(|p| p.track.is_some())
            .enumerate()
            .map(|(k, p)| KeyPoint {
                x: (p.xy[0] - 0.5) as f32,
                y: (p.xy[1] - 0.5) as f32,
                sigma: p.size as f32,
                response: 0.0,
                orientation: 0.0,
                location: k as u32,
                colour: [0; 3],
            })
            .collect();
        out.insert(cam.id, Photo { image: record.id, label: cam.label.clone(), width, height, start, keys });
    }
    Ok(out)
}

/// One verified pair of photo indices (a < b).
struct PairResult {
    a: usize,
    b: usize,
    kind: SupportKind,
    inliers: Vec<CandidateMatch>,
    poses: Vec<Pose>,
    level: u32,
}

/// Our verification of each photo pair on its shared tracks: the candidates of a pair are its
/// shared tracks (a track with two key points in one photo gives none there).
fn verify_pairs(
    photos: &[&Photo],
    tracks: &[Vec<(usize, u32)>],
    settings: &verify::Settings,
    counts: &mut BTreeMap<String, f64>,
) -> Vec<PairResult> {
    let mut candidates: BTreeMap<(usize, usize), Vec<CandidateMatch>> = BTreeMap::new();
    for t in tracks {
        for (k, (a, la)) in t.iter().enumerate() {
            for (b, lb) in &t[k + 1..] {
                let ((a, la), (b, lb)) = if a < b { ((*a, *la), (*b, *lb)) } else { ((*b, *lb), (*a, *la)) };
                candidates.entry((a, b)).or_default().push(CandidateMatch {
                    location_a: la,
                    location_b: lb,
                    feature_a: la,
                    feature_b: lb,
                    d1: 0,
                    d2_a: 1,
                    d2_b: 1,
                });
            }
        }
    }
    let total: usize = candidates.values().map(Vec::len).sum();
    let list: Vec<((usize, usize), Vec<CandidateMatch>)> = candidates.into_iter().collect();
    let results: Vec<Option<PairResult>> = list
        .par_iter()
        .map(|((a, b), c)| {
            let (pa, pb) = (photos[*a], photos[*b]);
            let va = verify::View {
                camera: Some(&pa.start),
                points: &pa.keys,
                width: pa.width,
                height: pa.height,
            };
            let vb = verify::View {
                camera: Some(&pb.start),
                points: &pb.keys,
                width: pb.width,
                height: pb.height,
            };
            let seed = pair_seed(*a, *b);
            let v = verify::verify(c, &va, &vb, seed, settings);
            let VerifyOutcome::Verified { support, poses, level, .. } = v.outcome else { return None };
            let kind = match support {
                MatchSupport::General => SupportKind::General,
                MatchSupport::Planar => SupportKind::Planar,
                MatchSupport::Rotation => SupportKind::Rotation,
            };
            Some(PairResult { a: *a, b: *b, kind, inliers: v.inliers, poses, level })
        })
        .collect();
    let verified: Vec<PairResult> = results.into_iter().flatten().collect();
    counts.insert("candidate_pairs".into(), list.len() as f64);
    counts.insert("candidate_matches".into(), total as f64);
    counts.insert("verified_pairs".into(), verified.len() as f64);
    counts.insert("verified_matches".into(), verified.iter().map(|p| p.inliers.len()).sum::<usize>() as f64);
    counts.insert(
        "verified_mean_level".into(),
        verified.iter().map(|p| f64::from(p.level)).sum::<f64>() / verified.len().max(1) as f64,
    );
    verified
}

/// A pair seed from the photo indices (the stage takes it from the pair's key; any fixed value
/// gives a repeatable run).
fn pair_seed(a: usize, b: usize) -> u64 {
    (a as u64) << 32 | b as u64
}

/// Our C3 method on `links`, as the stage runs it.
fn orient_links(
    inventory: &Inventory,
    links: &Links,
    labels: &BTreeMap<ImageId, String>,
) -> Result<(Oriented, f64), String> {
    let settings = c03_orient::Settings::read(&BTreeMap::new())?;
    let plan = c03_orient::make_plan(inventory, links, &settings).map_err(|e| e.to_string())?;
    let started = Instant::now();
    let result = parallaxcraft_sfm::orient(&plan.input, &plan.params, c03_orient::SEED);
    let secs = started.elapsed().as_secs_f64();
    let mut o = Oriented::default();
    let label =
        |k: u32| plan.images.get(k as usize).and_then(|i| labels.get(&i.id)).cloned().unwrap_or_default();
    let mut largest = 0;
    let (mut sum2, mut sum2s, mut n) = (0.0, 0.0, 0.0);
    for (_, g) in &result.groups {
        if g.failure.is_some() {
            continue;
        }
        if o.f.is_none() {
            o.f = g.sensors.first().map(|s| s.terms.f);
        }
        for c in &g.components {
            o.components += 1;
            let w = c.residuals.count as f64;
            sum2 += c.residuals.rms_px.powi(2) * w;
            sum2s += c.residuals.rms_normalised.powi(2) * w;
            n += w;
            for p in &c.points {
                let s: Vec<usize> = p.support.iter().map(|k| o.index(&label(*k))).collect();
                if s.len() >= 2 {
                    o.points.push(s);
                }
            }
            if c.images.len() > largest {
                largest = c.images.len();
                o.poses = c.images.iter().map(|i| (label(i.image), i.pose)).collect();
            }
        }
    }
    o.rms_px = (sum2 / n.max(1.0)).sqrt();
    o.rms_scale = (sum2s / n.max(1.0)).sqrt();
    o.not_oriented = result.not_oriented.iter().map(|(k, why)| format!("{}: {why}", label(*k))).collect();
    Ok((o, secs))
}

/// Our C2 and C3 through the stage harness at a detection size, as an [`Oriented`].
fn ours_through_stages(
    h: &mut StageHarness,
    list: ContentHash,
    size: &str,
    labels: &BTreeMap<ImageId, String>,
) -> Result<(Oriented, f64, BTreeMap<String, f64>), String> {
    let started = Instant::now();
    let state = h.run_with_params("c02", &[("c01", list)], &[("size", size)]).map_err(err)?;
    let matches = published(&state, "c02")?;
    let state = h.run("c03", &[("c01", list), ("c02", matches)]).map_err(err)?;
    let orientation = published(&state, "c03")?;
    let secs = started.elapsed().as_secs_f64();
    let store = h.engine().project().store();
    let links = c03_orient::read_links(store, &matches).map_err(err)?;
    let mut counts = BTreeMap::new();
    counts.insert("tracks".into(), links.track_count as f64);
    counts.insert("verified_pairs".into(), links.pairs.len() as f64);
    let (_, components, review) = c03_orient::read_orientation(store, &orientation).map_err(err)?;
    let mut o = Oriented { components: components.len(), ..Oriented::default() };
    let (mut sum2, mut sum2s, mut n) = (0.0, 0.0, 0.0);
    for r in &review.components {
        let w = r.residuals.count as f64;
        sum2 += r.residuals.rms_px.powi(2) * w;
        sum2s += r.residuals.rms_normalised.powi(2) * w;
        n += w;
    }
    o.rms_px = (sum2 / f64::max(n, 1.0)).sqrt();
    o.rms_scale = (sum2s / f64::max(n, 1.0)).sqrt();
    let label = |i: &ImageId| labels.get(i).cloned().unwrap_or_default();
    let mut largest = 0;
    for c in &components {
        if o.f.is_none() {
            o.f = c.calibrations.first().map(|s| s.terms.f);
        }
        for p in &c.points {
            let s: Vec<usize> = p.support.iter().map(|i| o.index(&label(i))).collect();
            if s.len() >= 2 {
                o.points.push(s);
            }
        }
        if c.cameras.len() > largest {
            largest = c.cameras.len();
            o.poses = c.cameras.iter().map(|k| (label(&k.image), k.pose)).collect();
        }
    }
    o.not_oriented =
        review.not_oriented.iter().map(|n| format!("{}: {}", label(&n.image), n.reason)).collect();
    Ok((o, secs, counts))
}

/// The C3 rows (see the module header).
pub(super) fn c03_rows(
    h: &mut StageHarness,
    r: &Reference,
    list: ContentHash,
    inventory: &Inventory,
    report: &mut Report,
) -> Result<(), String> {
    let by_camera = photos(r, inventory)?;
    let ids: Vec<u32> = by_camera.keys().copied().collect();
    let photos: Vec<&Photo> = by_camera.values().collect();
    let index: BTreeMap<u32, usize> = ids.iter().enumerate().map(|(k, id)| (*id, k)).collect();
    let labels: BTreeMap<ImageId, String> = inventory
        .images
        .iter()
        .filter_map(|i| Some((i.id, Path::new(&i.source.path).file_stem()?.to_str()?.to_string())))
        .collect();
    let reference = reference_oriented(r, &photos, report);

    // The reference's tracks: (photo index, key point) per projection with a track; a photo
    // with two key points in one track keeps neither there.
    let mut by_track: BTreeMap<u32, Vec<(usize, u32)>> = BTreeMap::new();
    for (id, projections) in &r.ties.projections {
        let Some(&k) = index.get(id) else { continue };
        for (loc, t) in projections.iter().filter_map(|p| p.track).enumerate() {
            by_track.entry(t).or_default().push((k, loc as u32));
        }
    }
    let ref_tracks: Vec<Vec<(usize, u32)>> = by_track
        .into_values()
        .map(|t| {
            let seen: BTreeMap<usize, usize> = t.iter().fold(BTreeMap::new(), |mut m, (k, _)| {
                *m.entry(*k).or_insert(0) += 1;
                m
            });
            t.into_iter().filter(|(k, _)| seen[k] == 1).collect::<Vec<_>>()
        })
        .filter(|t| t.len() >= 2)
        .collect();
    report.reader.insert("reference_tracks".into(), ref_tracks.len() as f64);
    report
        .reader
        .insert("reference_track_projections".into(), ref_tracks.iter().map(Vec::len).sum::<usize>() as f64);
    let link_tracks = |t: &[Vec<(usize, u32)>]| -> Vec<LinkTrack> {
        t.iter()
            .enumerate()
            .map(|(id, obs)| LinkTrack {
                id: id as u32,
                selected: true,
                stationary: false,
                locations: obs.iter().map(|(_, loc)| *loc).collect(),
                obs: obs
                    .iter()
                    .map(|(k, loc)| {
                        let key = &photos[*k].keys[*loc as usize];
                        (photos[*k].image, [f64::from(key.x), f64::from(key.y)], f64::from(key.sigma))
                    })
                    .collect(),
            })
            .collect()
    };
    let link_pairs = |v: &[PairResult]| -> Vec<(ImageId, ImageId, SupportKind, u32, Vec<Pose>)> {
        v.iter()
            .map(|p| (photos[p.a].image, photos[p.b].image, p.kind, p.inliers.len() as u32, p.poses.clone()))
            .collect()
    };
    let locations: Vec<u32> = photos.iter().map(|p| p.keys.len() as u32).collect();
    let verified_tracks = |v: &[PairResult]| -> Result<Vec<Vec<(usize, u32)>>, String> {
        let pairs: Vec<tracks::PairMatches<'_>> = v
            .iter()
            .map(|p| tracks::PairMatches {
                a: p.a as u32,
                b: p.b as u32,
                inliers: p.inliers.len() as u32,
                matches: &p.inliers,
            })
            .collect();
        let set = tracks::build(&locations, &pairs).map_err(err)?;
        Ok(set.tracks().map(|t| t.iter().map(|&(i, l)| (i as usize, l)).collect()).collect())
    };

    let defaults = verify::Settings::default();
    let widest = verify::Settings { ladder_levels: 1, ..defaults };
    for (stage, settings, rebuilt) in
        [("c03", defaults, false), ("c03 verified", defaults, true), ("c03 verified widest", widest, true)]
    {
        let mut counts = BTreeMap::new();
        let started = Instant::now();
        let verified = verify_pairs(&photos, &ref_tracks, &settings, &mut counts);
        let verify_secs = started.elapsed().as_secs_f64();
        let t = if rebuilt { verified_tracks(&verified)? } else { ref_tracks.clone() };
        let links = Links {
            tracks: link_tracks(&t),
            track_count: t.len(),
            pairs: link_pairs(&verified),
            absent: vec![],
            starts: BTreeMap::new(),
            provisional: vec![],
            waiting: vec![],
            features: BTreeMap::new(),
            // No stored pairs: the verification again has nothing to verify.
            ordinary: vec![],
            track_ids: t.len() as u32,
            tie_limit: 0,
            tie_masks: vec![],
        };
        let (o, secs) = orient_links(inventory, &links, &labels)?;
        let input = if rebuilt {
            "the reference's tracks, rebuilt from our verification's inliers"
        } else {
            "the reference's tracks"
        };
        let mut row = row_of(stage, input, &o, &reference, secs);
        counts.insert("tracks_in".into(), t.len() as f64);
        counts.insert("track_projections_in".into(), t.iter().map(Vec::len).sum::<usize>() as f64);
        counts.insert("verify_seconds".into(), verify_secs);
        row.ours.extend(counts);
        eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
        report.rows.push(row);
    }

    // Part 2: our own C2 and C3 against the reference's tie points.
    for size in ["1/4", "1/2"] {
        match ours_through_stages(h, list, size, &labels) {
            Ok((o, secs, counts)) => {
                let mut row = row_of(&format!("c02+c03 {size}"), "our photos", &o, &reference, secs);
                row.ours.extend(counts);
                eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
                report.rows.push(row);
            }
            Err(e) => {
                report.rows.push(Row { stage: format!("c02+c03 {size}"), notes: vec![e], ..Row::default() })
            }
        }
    }
    Ok(())
}

/// Part 3: our C1 to C3 on the synthetic sets with camera truth, at each detection size: the
/// oriented share, the camera centre errors (the truth's unit; mean as the reference's figure
/// for `synthetic-ring24`, and RMS and largest) and rotation errors after one similarity fit, and
/// the focal length error. A harness of its own per set and size in `work`.
pub(super) fn truth_rows(
    repo: &Path,
    work: &Path,
    sizes: &[&str],
    report: &mut Report,
) -> Result<(), String> {
    for name in ["synthetic-ring24", "synthetic-object", "synthetic-aerial", "synthetic-reference"] {
        let manifest = crate::manifest::load_named(repo, name).map_err(err)?;
        let fixture = crate::fixture::Fixture::open(&manifest, repo).map_err(err)?;
        let truth = fixture.truth().map_err(err)?;
        let stem = |p: &str| Path::new(p).file_stem().and_then(|s| s.to_str()).map(String::from);
        let poses: BTreeMap<String, Pose> =
            truth.cameras.iter().filter_map(|c| Some((stem(c.photo.as_deref()?)?, c.pose))).collect();
        let f_truth = truth.cameras.first().map_or(f64::NAN, |c| c.terms.f);
        for size in sizes {
            let mut row = Row {
                stage: format!("c03 truth {name} {size}"),
                input: "our photos".into(),
                ..Row::default()
            };
            let folder = work.join(format!("{name}-{}", size.replace('/', "_")));
            let result = (|| -> Result<(), String> {
                let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
                let mut h = StageHarness::with_slots(&folder, slots).map_err(err)?;
                h.engine_mut().set_gpu_in_threads(Some(parallaxcraft_gpu::GpuSetting::Auto));
                h.add_source(&fixture.pipeline_input().photos).map_err(err)?;
                let list = published(&h.run("c01", &[]).map_err(err)?, "c01")?;
                let inventory = parallaxcraft_pipeline::stages::c01_ingest::read_inventory(
                    h.engine().project().store(),
                    &list,
                )
                .map_err(err)?;
                let labels: BTreeMap<ImageId, String> =
                    inventory.images.iter().filter_map(|i| Some((i.id, stem(&i.source.path)?))).collect();
                let (o, secs, _) = ours_through_stages(&mut h, list, size, &labels)?;
                row.seconds = Some(secs);
                row.ours.insert("oriented".into(), o.poses.len() as f64);
                row.ours.insert("tie_points".into(), o.points.len() as f64);
                row.ours.insert("rms_px".into(), o.rms_px);
                row.reference.insert("cameras".into(), poses.len() as f64);
                row.reference.insert("f_px".into(), f_truth);
                if let Some(f) = o.f {
                    row.ours.insert("f_px".into(), f);
                    row.ours.insert("f_error_share".into(), (f - f_truth) / f_truth);
                }
                let e = pose_errors(&poses, &o.poses)?;
                row.ours.insert("centre_mean".into(), e.centre_mean);
                row.ours.insert("centre_rms".into(), e.centre_rms);
                row.ours.insert("centre_max".into(), e.centre_max);
                row.ours.insert("centre_rms_share".into(), e.centre_rms / e.size.max(f64::MIN_POSITIVE));
                row.ours.insert("rotation_rms_deg".into(), e.rotation_rms_deg);
                row.ours.insert("rotation_max_deg".into(), e.rotation_max_deg);
                Ok(())
            })();
            if let Err(e) = result {
                row.notes.push(e);
            }
            let _ = std::fs::remove_dir_all(&folder);
            eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
            report.rows.push(row);
        }
    }
    Ok(())
}
