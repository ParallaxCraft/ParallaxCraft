//! The track extension with known poses (plans/fv/sparse.md §5.5 "Track extension with known
//! poses"; pxc-kpa8): each point of an oriented part is projected into the oriented images next
//! to its track's images, and a C1 key point near the prediction extends the track. Matching with
//! known cameras is the point transfer of Hartley and Zisserman 2004 (ch. 15); the rules inside
//! the band are those of the guided matching of the match stage (sparse §5.4 "Guided matching"),
//! with the band from the point's own covariance instead of a pair's epipolar geometry.
//!
//! Why: at a long forward step, a point ahead of image i+2 is out of reach of image i, so no
//! track spans three images in a row there and the length of the step rests on a loop closure
//! alone. The detector finds most of these points again in image i+2, but the descriptor search
//! of the whole image does not match them (the descriptors change too much over the step), and
//! the guided matching of the match stage needs a verified pair first. With the poses known, the
//! search is a few pixels wide (pxc-tv9s: 50-90 points of a skip-2 pair detected again within
//! 1.5 px, 1-3 of them matched by the descriptor search).
//!
//! **When.** After the end sequence of a group, on its published components; the end sequence
//! then runs again from them on the extended tracks ([`crate::extend_after_end`]). The weak steps
//! are where the parts of the reconstruction meet: before the end sequence no part holds both
//! sides of one, and the joined poses there put the predictions tens of pixels off (dev-corridor:
//! 16-26 px across its seams); after it they are within a pixel.
//!
//! **Targets.** A point is projected into each oriented image of its part that is a neighbour of
//! an image of its track (a verified pair of the input, or the next or previous image of the
//! image list) and holds no observation of the track, and where an image of the track and the
//! target are a weak step: no verified pair, and fewer than [`ExtendParams::weak_tracks`]
//! selected tracks hold both. Over verified pairs the match stage has searched the point already
//! (with its guided matching), and what it left there moved weakly determined focals
//! (dev-hard-critical-link, where every pair is verified: held-out errors 0.51 to 1.29 px); over
//! pairs that many tracks tie, the observations added moved the ring's rotations by a uniform
//! 0.006° and phone-28's by a few per cent, for no gain. The projection must lie in the raster
//! and in front of the camera.
//!
//! **The band.** The point's covariance with the cameras fixed (its observations' standard
//! deviations as the adjustment weighs them) is carried into the target image; the position
//! noise of the location's key point ([`ExtendParams::key_accuracy`] times its feature scale) is
//! added on each axis. A location of the target image is in the band when its Mahalanobis
//! distance is at most [`ExtendParams::chi2`]; a prediction whose point covariance alone is wider
//! than [`ExtendParams::max_share`] of the mean image side is not searched (the point does not
//! fix its place there).
//!
//! **The rules inside the band**, as the guided matching of the match stage: the location
//! distance (the smallest squared distance of the key points of the track's location in its
//! source image, the image of the track nearest in view to the target, and of a location in the
//! band); the best location against the second best of the wider ring ([`ExtendParams::ring`]
//! times the band), by the ratio test for 0.8 on squared distances. A band whose ring holds one
//! location has no second: there the ratio test takes the target image's reference distance, the
//! median second distance of its other predictions (the median over all images when it has
//! none), as the guided matching takes the pair's. The best location must be in no track of the
//! input at the target image (an observation of another track there is not this point's to take).
//! A location that two predictions take goes to the better one only when it passes the same
//! ratio test against the other, else to neither: one-to-one.
//!
//! **Agreement.** A key point found must agree in its change of orientation and scale with the
//! others of its part (sparse §5.4 "Agreement with the first inliers"): the change predicted
//! from the poses (a step along the source key point's orientation on the plane of the point
//! facing the source camera, carried into the target image) is taken from the observed one, and
//! the residuals of the part's found key points give a centre and a robust spread (median
//! absolute deviation, at least [`ExtendParams::min_angle_spread_deg`] and
//! [`ExtendParams::min_scale_spread`]); a key point within [`ExtendParams::agreement_spreads`]
//! spreads of both extends its track. A part with fewer than [`ExtendParams::min_agreement`]
//! found key points gets none.
//!
//! The observations added are marked ([`crate::ObsIn::added`]): the end sequence judges them as
//! any other observation, and they never count as evidence of a link (the link decision is made
//! before this step).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use nalgebra::{Matrix2, Matrix2x3, Matrix3, Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ReconRecord;
use crate::input::{ObsIn, SfmInput};
use crate::model::{Ctx, Point, Recon};
use crate::params::Params;

/// The length of a key point descriptor (the C1 feature sets).
pub const DESCRIPTOR_LEN: usize = 128;

/// One key point of an image, as C1 detected it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    /// The stored-grid pixel, the centre of the first pixel at (0, 0).
    pub pixel: [f32; 2],
    /// The feature scale in image pixels.
    pub sigma: f32,
    /// Radians, of the pixel axes.
    pub orientation: f32,
    /// The location: key points at one place with other orientations share it.
    pub location: u32,
}

/// The key points of an image with their descriptors, ordered by location.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageKeys {
    pub keys: Vec<Key>,
    pub descriptors: Vec<[u8; DESCRIPTOR_LEN]>,
}

/// Where the step reads the key points of an image: `None` when the image has none.
pub trait KeySource: Sync {
    fn keys(&self, image: u32) -> Result<Option<ImageKeys>, String>;
}

/// The stated values of the step (versioned with the kernel, no step setting).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtendParams {
    /// The step runs.
    pub on: bool,
    /// The standard deviation of a key point's position on each axis, as a share of its feature
    /// scale: added to the predicted pixel's covariance for each location.
    pub key_accuracy: f64,
    /// The band: the squared Mahalanobis distance of a location from the prediction (9.21: 99 %
    /// of a two-dimensional normal).
    pub chi2: f64,
    /// The ring of the second distance: this many times the band's radius.
    pub ring: f64,
    /// The largest half axis of a band searched, as a share of the mean image side.
    pub max_share: f64,
    /// The agreement in orientation and scale change, as the guided matching's (sparse §5.4).
    pub agreement_spreads: f64,
    pub min_angle_spread_deg: f64,
    pub min_scale_spread: f64,
    pub min_agreement: usize,
    /// A weak step: an image pair that is not verified and that fewer selected tracks than this
    /// hold both images of (1: none). The step extends tracks over weak steps only.
    pub weak_tracks: usize,
}

impl Default for ExtendParams {
    fn default() -> Self {
        Self {
            on: true,
            key_accuracy: 0.2,
            chi2: 9.21,
            ring: 2.0,
            max_share: 0.05,
            agreement_spreads: 3.0,
            min_angle_spread_deg: 2.0,
            min_scale_spread: 0.05,
            min_agreement: 8,
            weak_tracks: 1,
        }
    }
}

/// What the step did, counted apart from the matches.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtendRecord {
    /// Projections searched: a point in an image next to its track.
    pub predicted: u64,
    /// Of them with a location in the band.
    pub in_band: u64,
    /// Of them passing the ratio test and free locations.
    pub distinct: u64,
    /// Of them one-to-one.
    pub one_to_one: u64,
    /// Observations added (agreeing), and the tracks they extend.
    pub added: u64,
    pub tracks: u64,
    /// Source observations whose location the key points of their image do not hold.
    pub unlocated: u64,
}

impl ExtendRecord {
    /// Adds the counts of another run (of another group).
    pub fn add(&mut self, other: &Self) {
        self.predicted += other.predicted;
        self.in_band += other.in_band;
        self.distinct += other.distinct;
        self.one_to_one += other.one_to_one;
        self.added += other.added;
        self.tracks += other.tracks;
        self.unlocated += other.unlocated;
    }
}

/// One projection of a point into a target image.
struct Prediction {
    part: usize,
    track: usize,
    source: u32,
    target: u32,
    pixel: Vector2<f64>,
    /// The covariance of the predicted pixel (from the point, cameras fixed).
    cov: Matrix2<f64>,
    /// The half side of the box that holds the ring.
    reach: f64,
}

/// A location found for a prediction: the best location of its band and its distances.
#[derive(Clone, Copy)]
struct Found {
    prediction: usize,
    location: u32,
    /// The squared descriptor distances of the best location and of the second of the ring.
    best: u32,
    second: Option<u32>,
    /// The key point pair of the best distance: index into the source keys of the prediction,
    /// and into the target image's keys.
    source_key: usize,
    target_key: Key,
}

/// The source key points of an observation: orientation, scale, pixel, descriptor.
#[derive(Clone)]
struct SourceKey {
    key: Key,
    descriptor: [u8; DESCRIPTOR_LEN],
}

/// The ratio test for 0.8 on squared distances, as the match stage's (25 d₁ < 16 d₂).
fn ratio_passes(d1: u32, d2: u32) -> bool {
    25 * u64::from(d1) < 16 * u64::from(d2)
}

/// The squared distance of two 8-bit descriptors, exact (the match stage's).
fn distance(a: &[u8; DESCRIPTOR_LEN], b: &[u8; DESCRIPTOR_LEN]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (i32::from(*x) - i32::from(*y)).unsigned_abs().pow(2)).sum()
}

/// The angle in (−π, π].
fn wrap(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    let r = (a + std::f64::consts::PI).rem_euclid(t) - std::f64::consts::PI;
    if r <= -std::f64::consts::PI { r + t } else { r }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn pixel_bits(p: [f64; 2]) -> (u32, u32) {
    ((p[0] as f32).to_bits(), (p[1] as f32).to_bits())
}

/// The derivative of the pixel by the scene point, and the pixel, of a point in an image.
fn project(
    camera: &Camera,
    pose: &parallaxcraft_types::Pose,
    x: &Vector3<f64>,
) -> Option<(Vector2<f64>, Matrix2x3<f64>)> {
    let xc = pose.scene_to_camera(x);
    let Projection::InRaster(_) = camera.project(&xc) else { return None };
    let d = camera.project_with_derivatives(&xc)?;
    let r: Matrix3<f64> = pose.rotation.to_rotation_matrix().into_inner();
    Some((d.pixel, d.d_point * r))
}

/// The images next to each image: its verified pairs and its neighbours in the image list.
fn neighbours(input: &SfmInput) -> BTreeMap<u32, BTreeSet<u32>> {
    let mut out: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut add = |a: u32, b: u32| {
        if a != b {
            out.entry(a).or_default().insert(b);
            out.entry(b).or_default().insert(a);
        }
    };
    for p in &input.pairs {
        add(p.a, p.b);
    }
    let mut ids: Vec<u32> = input.images.iter().map(|i| i.id).collect();
    ids.sort_unstable();
    for w in ids.windows(2) {
        add(w[0], w[1]);
    }
    out
}

/// The image pairs that are no weak step: verified pairs, and pairs that at least `weak_tracks`
/// selected tracks hold both images of.
fn connected_pairs(input: &SfmInput, weak_tracks: usize) -> BTreeSet<(u32, u32)> {
    let mut out: BTreeSet<(u32, u32)> = input.pairs.iter().map(|q| (q.a.min(q.b), q.a.max(q.b))).collect();
    let mut shared: HashMap<(u32, u32), usize> = HashMap::new();
    for t in input.tracks.iter().filter(|t| t.selected) {
        let images: BTreeSet<u32> = t.obs.iter().map(|o| o.image).collect();
        let images: Vec<u32> = images.into_iter().collect();
        for (k, &a) in images.iter().enumerate() {
            for &b in &images[k + 1..] {
                *shared.entry((a, b)).or_default() += 1;
            }
        }
    }
    out.extend(shared.into_iter().filter(|(_, n)| *n >= weak_tracks).map(|(k, _)| k));
    out
}

/// The predictions of the points of a part: each point on its own, on the threads of the task,
/// in point order.
fn predict(
    ctx: &Ctx<'_>,
    part: usize,
    recon: &Recon,
    next: &BTreeMap<u32, BTreeSet<u32>>,
    connected: &BTreeSet<(u32, u32)>,
    p: &ExtendParams,
) -> Vec<Prediction> {
    let points: Vec<_> = recon.points.iter().collect();
    points
        .par_iter()
        .with_min_len(256)
        .flat_map_iter(|&(&(id, _), point)| predict_point(ctx, part, recon, (next, connected), p, id, point))
        .collect()
}

/// The neighbours of each image and the connected pairs ([`connected_pairs`]).
type Around<'a> = (&'a BTreeMap<u32, BTreeSet<u32>>, &'a BTreeSet<(u32, u32)>);

/// The predictions of one point of a part.
fn predict_point(
    ctx: &Ctx<'_>,
    part: usize,
    recon: &Recon,
    (next, connected): Around<'_>,
    p: &ExtendParams,
    id: u32,
    point: &Point,
) -> Vec<Prediction> {
    let mut out = Vec::new();
    if !point.on || point.active.len() < 2 {
        return out;
    }
    let Some(&ti) = ctx.track_index.get(&id) else { return out };
    let track = &ctx.input.tracks[ti];
    if !track.selected {
        return out;
    }
    let seen: BTreeSet<u32> = track.obs.iter().map(|o| o.image).collect();
    // The point's normal matrix with the cameras fixed.
    let mut normal = Matrix3::zeros();
    let mut views = Vec::new();
    for &i in &point.active {
        let (Some(pose), Some(camera)) = (recon.poses.get(&i), recon.camera_of(ctx, i)) else { continue };
        let Some(d) = camera.project_with_derivatives(&pose.scene_to_camera(&point.x)) else { continue };
        let j = d.d_point * pose.rotation.to_rotation_matrix().into_inner();
        let s = ctx.sigma(ti, i);
        normal += j.transpose() * j / (s * s);
        views.push((i, pose.centre()));
    }
    if views.len() < 2 {
        return out;
    }
    let Some(cov) = normal.try_inverse() else { return out };
    let targets: BTreeSet<u32> = point
        .active
        .iter()
        .flat_map(|i| next.get(i).into_iter().flatten().copied())
        .filter(|t| !seen.contains(t) && recon.poses.contains_key(t))
        // Over a weak pair only: where every image of the track is connected with the
        // target, the match stage has searched the point there already, or tracks tie them.
        .filter(|&t| seen.iter().any(|&a| !connected.contains(&(a.min(t), a.max(t)))))
        .collect();
    for t in targets {
        let (Some(pose), Some(camera)) = (recon.poses.get(&t), recon.camera_of(ctx, t)) else { continue };
        let Some((pixel, j)) = project(&camera, pose, &point.x) else { continue };
        let s = &ctx.input.sensors[ctx.image_sensor[&t]];
        let side = 0.5 * (f64::from(s.width) + f64::from(s.height));
        let c = j * cov * j.transpose();
        let major = c.symmetric_eigenvalues().max().max(0.0).sqrt() * p.chi2.sqrt();
        if !major.is_finite() || major > p.max_share * side {
            continue;
        }
        // The source: the track's view nearest to the target in direction and distance.
        let ct = pose.centre();
        let to_t = point.x - ct;
        let source = views
            .iter()
            .map(|(i, c)| {
                let to_s = point.x - c;
                let angle = to_s.angle(&to_t);
                let ratio = (to_s.norm() / to_t.norm()).ln().abs();
                (angle + ratio, *i)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let Some((_, source)) = source else { continue };
        // The box of the ring holds key points up to twice the scale the source predicts.
        let depth = |i: u32| recon.poses.get(&i).map(|q| q.scene_to_camera(&point.x).z);
        let (Some(zs), Some(zt)) = (depth(source), depth(t)) else { continue };
        let scale = 2.0 * ctx.feature_scale(ti, source) * (zs / zt).abs();
        let floor = p.key_accuracy * scale;
        let reach = p.ring * (p.chi2 * (c.symmetric_eigenvalues().max().max(0.0) + floor * floor)).sqrt();
        out.push(Prediction { part, track: ti, source, target: t, pixel, cov: c, reach });
    }
    out
}

/// The key point indices of each location of an image, by the bits of its pixel.
fn by_position(keys: &ImageKeys) -> HashMap<(u32, u32), std::ops::Range<usize>> {
    let mut out: HashMap<(u32, u32), std::ops::Range<usize>> = HashMap::new();
    let mut k = 0;
    while k < keys.keys.len() {
        let loc = keys.keys[k].location;
        let mut e = k + 1;
        while e < keys.keys.len() && keys.keys[e].location == loc {
            e += 1;
        }
        let p = keys.keys[k].pixel;
        out.entry((p[0].to_bits(), p[1].to_bits())).or_insert(k..e);
        k = e;
    }
    out
}

/// The locations of an image in cells of `cell` pixels: (first key, end) of each.
struct Grid {
    cell: f64,
    cells: HashMap<(i64, i64), Vec<(usize, usize)>>,
}

impl Grid {
    fn new(keys: &ImageKeys, cell: f64) -> Self {
        let mut cells: HashMap<(i64, i64), Vec<(usize, usize)>> = HashMap::new();
        let mut k = 0;
        while k < keys.keys.len() {
            let loc = keys.keys[k].location;
            let mut e = k + 1;
            while e < keys.keys.len() && keys.keys[e].location == loc {
                e += 1;
            }
            let p = keys.keys[k].pixel;
            let at = ((f64::from(p[0]) / cell).floor() as i64, (f64::from(p[1]) / cell).floor() as i64);
            cells.entry(at).or_default().push((k, e));
            k = e;
        }
        Self { cell, cells }
    }

    fn around(&self, centre: &Vector2<f64>, reach: f64, mut f: impl FnMut(usize, usize)) {
        let lo = ((centre.x - reach) / self.cell).floor() as i64;
        let hi = ((centre.x + reach) / self.cell).floor() as i64;
        let top = ((centre.y - reach) / self.cell).floor() as i64;
        let bottom = ((centre.y + reach) / self.cell).floor() as i64;
        for y in top..=bottom {
            for x in lo..=hi {
                for &(k, e) in self.cells.get(&(x, y)).into_iter().flatten() {
                    f(k, e);
                }
            }
        }
    }
}

/// The predicted change of orientation (radians) and log scale of a key point from the source
/// image to the target: a step along the source key point's orientation, both ends on the plane
/// through the point facing the source camera (on the rays of the key point and of the step's
/// end, so that the point's own reprojection error is not in the step), carried into the target
/// image. The step is a few feature scales: the change is that of the local map.
fn predicted_change(
    ctx: &Ctx<'_>,
    recon: &Recon,
    x: &Vector3<f64>,
    source: u32,
    target: u32,
    key: &Key,
) -> Option<(f64, f64)> {
    let (ps, cs) = (recon.poses.get(&source)?, recon.camera_of(ctx, source)?);
    let (pt, ct) = (recon.poses.get(&target)?, recon.camera_of(ctx, target)?);
    let step = (4.0 * f64::from(key.sigma)).max(2.0);
    let (sin, cos) = f64::from(key.orientation).sin_cos();
    let from = Vector2::new(f64::from(key.pixel[0]), f64::from(key.pixel[1]));
    let to = from + Vector2::new(step * cos, step * sin);
    let depth = ps.scene_to_camera(x).z;
    if depth <= 0.0 {
        return None;
    }
    let on_plane = |pixel: &Vector2<f64>| -> Option<Vector3<f64>> {
        let ray = cs.back_project(pixel).ok()?.direction.into_inner();
        (ray.z > 1e-9).then(|| ps.camera_to_scene(&(ray * (depth / ray.z))))
    };
    let a = ct.project(&pt.scene_to_camera(&on_plane(&from)?)).valid_pixel()?;
    let b = ct.project(&pt.scene_to_camera(&on_plane(&to)?)).valid_pixel()?;
    let v = b - a;
    let len = v.norm();
    (len.is_finite() && len > 0.0)
        .then(|| (wrap(v.y.atan2(v.x) - f64::from(key.orientation)), (len / step).ln()))
}

/// Extends the tracks of the oriented parts by the key points of their images. Returns the input
/// with the tracks extended (`None` when nothing was added) and the record.
pub fn extend(
    input: &SfmInput,
    params: &Params,
    parts: &[ReconRecord],
    source: &dyn KeySource,
) -> Result<(Option<SfmInput>, ExtendRecord), String> {
    let p = params.extend;
    let mut record = ExtendRecord::default();
    if !p.on {
        return Ok((None, record));
    }
    let ctx = Ctx::new(input, params);
    let next = neighbours(input);
    let connected = connected_pairs(input, p.weak_tracks);
    let recons: Vec<Recon> = parts.iter().filter_map(|r| r.recon(input)).collect();
    let predictions: Vec<Prediction> = recons
        .par_iter()
        .enumerate()
        .flat_map_iter(|(k, r)| predict(&ctx, k, r, &next, &connected, &p))
        .collect();
    record.predicted = predictions.len() as u64;
    if predictions.is_empty() {
        return Ok((None, record));
    }

    // The source key points of each (source image, track), one read of each source image.
    let mut wanted: BTreeMap<u32, BTreeSet<usize>> = BTreeMap::new();
    for q in &predictions {
        wanted.entry(q.source).or_default().insert(q.track);
    }
    // Per source image: the source key points of each track, and the tracks not located.
    type Read = (u32, Vec<(usize, Vec<SourceKey>)>, u64);
    let read: Vec<Read> = wanted
        .par_iter()
        .map(|(&image, tracks)| -> Result<_, String> {
            let Some(keys) = source.keys(image)? else { return Ok((image, vec![], tracks.len() as u64)) };
            let at = by_position(&keys);
            let mut out = Vec::with_capacity(tracks.len());
            let mut missing = 0;
            for &ti in tracks {
                let Some(o) = input.tracks[ti].obs.iter().find(|o| o.image == image) else { continue };
                match at.get(&pixel_bits(o.pixel)) {
                    Some(r) => out.push((
                        ti,
                        r.clone()
                            .map(|k| SourceKey { key: keys.keys[k], descriptor: keys.descriptors[k] })
                            .collect(),
                    )),
                    None => missing += 1,
                }
            }
            Ok((image, out, missing))
        })
        .collect::<Result<_, _>>()?;
    let mut sources: HashMap<(u32, usize), Vec<SourceKey>> = HashMap::new();
    for (image, list, missing) in read {
        record.unlocated += missing;
        for (ti, keys) in list {
            sources.insert((image, ti), keys);
        }
    }

    // The search of each target image, one read of each.
    let mut by_target: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (k, q) in predictions.iter().enumerate() {
        by_target.entry(q.target).or_default().push(k);
    }
    // The pixels of the input's observations in each image: locations in a track already.
    let mut used: HashMap<u32, std::collections::HashSet<(u32, u32)>> = HashMap::new();
    for t in &input.tracks {
        for o in &t.obs {
            if by_target.contains_key(&o.image) {
                used.entry(o.image).or_default().insert(pixel_bits(o.pixel));
            }
        }
    }
    let empty = std::collections::HashSet::new();
    let (chi2, ring2) = (p.chi2, p.chi2 * p.ring * p.ring);
    let searched: Vec<(u32, Vec<Found>, u64)> = by_target
        .par_iter()
        .map(|(&image, list)| -> Result<_, String> {
            let Some(keys) = source.keys(image)? else { return Ok((image, vec![], 0)) };
            let grid = Grid::new(&keys, 8.0);
            let used = used.get(&image).unwrap_or(&empty);
            let mut out = Vec::new();
            let mut in_band = 0;
            for &k in list {
                let q = &predictions[k];
                let Some(src) = sources.get(&(q.source, q.track)) else { continue };
                // Each location of the ring: its distance, first key, source and target key of
                // the distance, and whether it is in the band.
                let mut ring: Vec<(u32, usize, usize, usize, bool)> = Vec::new();
                grid.around(&q.pixel, q.reach, |start, end| {
                    let pk = keys.keys[start].pixel;
                    let d = Vector2::new(f64::from(pk[0]), f64::from(pk[1])) - q.pixel;
                    let floor = p.key_accuracy * f64::from(keys.keys[start].sigma);
                    let Some(inverse) = (q.cov + Matrix2::identity() * (floor * floor)).try_inverse() else {
                        return;
                    };
                    let m = d.dot(&(inverse * d));
                    if m.is_nan() || m > ring2 {
                        return;
                    }
                    let mut best = (u32::MAX, 0, start);
                    for (si, s) in src.iter().enumerate() {
                        for (tk, d) in keys.descriptors.iter().enumerate().take(end).skip(start) {
                            let v = distance(&s.descriptor, d);
                            if v < best.0 {
                                best = (v, si, tk);
                            }
                        }
                    }
                    ring.push((best.0, start, best.1, best.2, m <= chi2));
                });
                let Some(&(d1, start, si, tk, _)) = ring.iter().filter(|c| c.4).min_by_key(|c| (c.0, c.1))
                else {
                    continue;
                };
                in_band += 1;
                let second = ring.iter().filter(|c| c.1 != start).map(|c| c.0).min();
                if used.contains(&(keys.keys[start].pixel[0].to_bits(), keys.keys[start].pixel[1].to_bits()))
                {
                    continue;
                }
                out.push(Found {
                    prediction: k,
                    location: keys.keys[start].location,
                    best: d1,
                    second,
                    source_key: si,
                    target_key: keys.keys[tk],
                });
            }
            Ok((image, out, in_band))
        })
        .collect::<Result<_, _>>()?;

    // The ratio test against the second location of the ring. A lone location has no second:
    // its reference is the median second distance of its target image (of all images when the
    // image has none), the distance of a key point of something else.
    let middle = |mut v: Vec<u32>| {
        v.sort_unstable();
        v.get(v.len() / 2).copied()
    };
    let all = middle(searched.iter().flat_map(|(_, l, _)| l.iter().filter_map(|f| f.second)).collect());
    let mut distinct: Vec<Found> = Vec::new();
    for (_, list, in_band) in &searched {
        record.in_band += in_band;
        let reference = middle(list.iter().filter_map(|f| f.second).collect()).or(all);
        distinct.extend(
            list.iter()
                .filter(|f| f.second.or(reference).is_some_and(|d2| ratio_passes(f.best, d2)))
                .copied(),
        );
    }
    record.distinct = distinct.len() as u64;

    // One-to-one: a location that two predictions take goes to the better one when it passes
    // the ratio test against the other.
    let mut claims: BTreeMap<(u32, u32), Vec<Found>> = BTreeMap::new();
    for f in distinct {
        claims.entry((predictions[f.prediction].target, f.location)).or_default().push(f);
    }
    let mut single: Vec<Found> = Vec::new();
    for (_, mut list) in claims {
        list.sort_by_key(|f| (f.best, f.prediction));
        if list.len() == 1 || ratio_passes(list[0].best, list[1].best) {
            single.push(list[0]);
        }
    }
    record.one_to_one = single.len() as u64;

    // The agreement in orientation and scale change, per part.
    let mut per_part: BTreeMap<usize, Vec<(Found, f64, f64)>> = BTreeMap::new();
    for f in single {
        let q = &predictions[f.prediction];
        let Some(src) = sources.get(&(q.source, q.track)) else { continue };
        let sk = src[f.source_key].key;
        let recon = &recons[q.part];
        let x = recon.points.get(&(input.tracks[q.track].id, 0)).map(|pt| pt.x);
        let Some(x) = x else { continue };
        let Some((angle, scale)) = predicted_change(&ctx, recon, &x, q.source, q.target, &sk) else {
            continue;
        };
        let observed_angle = f64::from(f.target_key.orientation) - f64::from(sk.orientation);
        let observed_scale = (f64::from(f.target_key.sigma) / f64::from(sk.sigma)).ln();
        if !observed_scale.is_finite() {
            continue;
        }
        per_part.entry(q.part).or_default().push((f, wrap(observed_angle - angle), observed_scale - scale));
    }
    let mut added: BTreeMap<usize, Vec<ObsIn>> = BTreeMap::new();
    for (_, list) in per_part {
        if list.len() < p.min_agreement {
            continue;
        }
        let (s, c) = list.iter().fold((0.0, 0.0), |(s, c), (_, a, _)| (s + a.sin(), c + a.cos()));
        let angle = s.atan2(c);
        let scale = median(&mut list.iter().map(|(_, _, l)| *l).collect::<Vec<_>>());
        let angle_spread =
            median(&mut list.iter().map(|(_, a, _)| wrap(a - angle).abs()).collect::<Vec<_>>())
                .max(p.min_angle_spread_deg.to_radians());
        let scale_spread = median(&mut list.iter().map(|(_, _, l)| (l - scale).abs()).collect::<Vec<_>>())
            .max(p.min_scale_spread);
        for (f, a, l) in list {
            if wrap(a - angle).abs() > p.agreement_spreads * angle_spread
                || (l - scale).abs() > p.agreement_spreads * scale_spread
            {
                continue;
            }
            let q = &predictions[f.prediction];
            let k = f.target_key;
            added.entry(q.track).or_default().push(ObsIn {
                image: q.target,
                pixel: [f64::from(k.pixel[0]), f64::from(k.pixel[1])],
                scale: f64::from(k.sigma),
                location: k.location,
                added: true,
            });
        }
    }
    record.added = added.values().map(|v| v.len() as u64).sum();
    record.tracks = added.len() as u64;
    if added.is_empty() {
        return Ok((None, record));
    }
    Ok((Some(add_observations(input, &added)), record))
}

/// Adds observations to the input's tracks, marked as added, each track's observations in image
/// order.
pub fn add_observations(input: &SfmInput, added: &BTreeMap<usize, Vec<ObsIn>>) -> SfmInput {
    let mut out = input.clone();
    for (&ti, obs) in added {
        let t = &mut out.tracks[ti];
        t.obs.extend(obs.iter().copied());
        t.obs.sort_by_key(|o| o.image);
    }
    out
}
