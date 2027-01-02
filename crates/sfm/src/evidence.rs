//! What the points of the verified pairs say about their rotations, for the rotation averaging of
//! the global and hybrid engines (plans/fv/sparse.md §5.5, "The global SfM trial", second round;
//! row M1-18).
//!
//! The match stage gives each pair one relative pose (or the twins of a plane), found with the
//! start calibration. Two things make such a pose wrong while its matches are right (pxc-ue5l,
//! measured against truth on the M1 synthetic scenes):
//!
//! - **The twin of a plane.** Points near one plane fit two essential matrices about equally
//!   well: the true one and the one of the plane's second decomposition (Ma, Soatto, Košecká,
//!   Sastry 2004, §5.3.3). A few points off the plane make the pair "general", and its one pose can
//!   be either. On hard-line 8 of 30 pairs held the twin (25° to 48° off), and as each group sees
//!   one plane the twins of its pairs closed their triangles.
//! - **The focal length.** A start 13 % off leaves 52 of 63 pair rotations more than 5° off.
//!
//! So the averaging asks the points again:
//!
//! 1. **The hypotheses of a pair** ([`hypotheses`]): the match stage's poses and those of the
//!    plane fitted to its shared tracks, each moved to the minimum of the robust epipolar cost
//!    of those tracks. A hypothesis that costs more than [`EvidenceParams::rival_cost`] times
//!    the best is refused by the pair's own points; the ones left are rivals.
//! 2. **The vote** ([`choose`]): each triangle of pairs gives each hypothesis of its three pairs
//!    the closure weight of the best choice that holds it. A pair gives the rotation of the
//!    largest sum when no rival comes near; a pair in no triangle gives its rotation only when
//!    it has no rival. (The triplet rule of Manam and Govindu 2024, weighted by the closure.)
//! 3. **The calibration** ([`calibrate`]): the triangles close only near the true focal length and
//!    distortion, so the closure of a sample of triangles chooses f and k1 of each sensor whose
//!    terms are free, before any reconstruction. A flat scene closes at every f; there the
//!    start stays.
//!
//! After the last adjustment of every engine the same closure tells whether the frame model
//! projects the lens at all ([`unfit_lenses`]).
//!
//! Deterministic (D24): fixed orders; the pairs are independent items of a parallel map.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector2};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_geometry::batch::RayPairs;
use parallaxcraft_geometry::homography::{self, SignedMap};
use parallaxcraft_geometry::observation::{RayObservation, RayPair};
use parallaxcraft_geometry::{essential, sample};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::end::{GroupResult, SensorResult};
use crate::input::PairIn;
use crate::model::Ctx;
use crate::rotavg::RelativeRotation;

/// The stated values of the pair evidence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceParams {
    /// The most shared tracks of a pair that are read (an even sample of them).
    pub pair_points: usize,
    /// A hypothesis whose cost is at most this times the cost of the pair's best is its rival.
    /// On the M1 scenes with boxes the true rotation costs up to 2.1 times the best wrong one,
    /// at the 90th percentile up to 1.6 times; the true rotations of the aerial, corridor and ring
    /// scenes stand alone at 2 for nine pairs in ten.
    pub rival_cost: f64,
    /// A pair gives no rotation when a rival has more than this share of the best vote.
    pub rival_vote: f64,
    /// The refinement of a hypothesis ends when a step gains less than this share of its cost
    /// (the starts of the verification use the same value).
    pub refine_gain: f64,
    /// Rotations closer than this are one hypothesis, degrees.
    pub distinct_deg: f64,
    /// The closure angle at which a triangle has half its weight, degrees.
    pub closure_deg: f64,
    /// The most triangles, and the most shared tracks of a pair, that [`calibrate`] reads.
    pub calibration_triangles: usize,
    pub calibration_points: usize,
    /// The closure of the found calibration over that of the start, below which the start
    /// stays. The flat groups of hard-line gain 5 % at 30 % off; a wrong f gains 3 to 40 times.
    pub calibration_gain: f64,
    /// A start whose triangles close with this mean weight is not searched.
    pub calibration_closed: f64,
    /// The triangles that the grid of f and k1 reads; the halving steps after it read all.
    pub calibration_coarse: usize,
    /// When the frame model of a sensor does not project its lens ([`unfit_lenses`]): the least
    /// closure of the fisheye model over that of the published calibration, the least closure
    /// itself, and the least median angle between its pair rotations and the published ones,
    /// degrees. Over the scenes of the M1 suites, tier 2R and phone-28 with the three engines, the
    /// wrong results of circular fisheyes give at least 1.23, 0.83 and 4.1°, and 1.07 and 2.3° at
    /// other matching settings, where few pairs are left and the distortion terms imitate the
    /// fisheye between them. The 128 right results give a ratio of at most 0.96, so the gain lies
    /// between; wrong models of ordinary lenses at most 0.42 for the closure.
    pub unfit_gain: f64,
    pub unfit_closure: f64,
    pub unfit_deg: f64,
}

impl Default for EvidenceParams {
    fn default() -> Self {
        Self {
            pair_points: 300,
            rival_cost: 2.0,
            rival_vote: 0.8,
            refine_gain: 1e-3,
            distinct_deg: 2.0,
            closure_deg: 1.0,
            calibration_triangles: 200,
            calibration_points: 100,
            calibration_gain: 1.5,
            calibration_closed: 0.45,
            calibration_coarse: 40,
            unfit_gain: 1.02,
            unfit_closure: 0.6,
            unfit_deg: 2.0,
        }
    }
}

/// The rotations that a pair's points admit (`R_b ≈ r R_a`, `a < b`).
#[derive(Clone, Debug, PartialEq)]
pub struct PairEvidence {
    pub a: u32,
    pub b: u32,
    pub inliers: u32,
    /// The rivals, the lowest cost first.
    pub rotations: Vec<UnitQuaternion<f64>>,
}

/// The start calibration of each sensor that images of `images` use (the usable ones).
pub fn start_cameras(ctx: &Ctx<'_>, images: &BTreeSet<u32>) -> BTreeMap<usize, Camera> {
    let sensors: BTreeSet<usize> = images.iter().filter_map(|i| ctx.usable_sensor(*i)).collect();
    sensors
        .into_iter()
        .filter_map(|s| {
            let sensor = &ctx.input.sensors[s];
            Some((s, Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms).ok()?))
        })
        .collect()
}

fn observe(camera: &Camera, pixel: &Vector2<f64>) -> Option<RayObservation> {
    let ray = camera.back_project(pixel).ok()?.direction.into_inner();
    let d = camera.project_with_derivatives(&ray)?;
    RayObservation::new(ray, &d.d_point)
}

/// The rays of the tracks that both images see, at most `most` of them, evenly over their order.
fn correspondences(
    ctx: &Ctx<'_>,
    cameras: &BTreeMap<usize, Camera>,
    a: u32,
    b: u32,
    most: usize,
) -> Option<RayPairs> {
    let (ca, cb) = (cameras.get(&ctx.usable_sensor(a)?)?, cameras.get(&ctx.usable_sensor(b)?)?);
    let shared: Vec<usize> =
        ctx.image_obs.get(&a)?.iter().map(|o| o.0).filter(|t| ctx.track_obs[*t].contains_key(&b)).collect();
    let take = shared.len().min(most);
    let pairs: Vec<RayPair> = (0..take)
        .map(|k| shared[k * shared.len() / take])
        .filter_map(|t| {
            Some(RayPair { a: observe(ca, &ctx.pixel(t, a)?)?, b: observe(cb, &ctx.pixel(t, b)?)? })
        })
        .collect();
    Some(RayPairs::from(pairs))
}

/// The plane that most of the correspondences lie near: the least-squares homography, fitted
/// again on its inliers at a threshold that falls to `theta`.
fn plane(pairs: &RayPairs, theta: f64) -> Option<(SignedMap, Vec<usize>)> {
    let mut set: Vec<usize> = (0..pairs.len()).collect();
    let mut map = homography::fit_linear(pairs, &set, &SignedMap { matrix: Matrix3::identity(), sign: 1.0 })?;
    for widen in [8.0, 2.0, 1.0] {
        let next = pairs.transfer_inliers(&map, widen * theta, 0)?;
        if next.len() < 8 {
            break;
        }
        map = homography::fit_linear(pairs, &next, &map)?;
        set = next;
    }
    Some((map, set))
}

/// The rotations that the shared tracks of a pair admit under `cameras` (module documentation,
/// step 1); a pair with fewer shared tracks than the inliers of a verified pair gives the match
/// stage's rotations as they are. `None`: a pair with no hypothesis (a pure rotation).
pub fn hypotheses(
    ctx: &Ctx<'_>,
    cameras: &BTreeMap<usize, Camera>,
    p: &PairIn,
    ep: &EvidenceParams,
    points: usize,
) -> Option<PairEvidence> {
    let (a, b) = (p.a.min(p.b), p.a.max(p.b));
    let given: Vec<(UnitQuaternion<f64>, nalgebra::Vector3<f64>)> = p
        .hypotheses
        .iter()
        .map(|h| {
            let back = h.rotation.inverse();
            if p.a < p.b { (h.rotation, h.translation) } else { (back, -(back * h.translation)) }
        })
        .filter(|(r, t)| r.coords.iter().chain(t.iter()).all(|v| v.is_finite()))
        .collect();
    let distinct = |all: &mut dyn Iterator<Item = UnitQuaternion<f64>>| {
        let mut out: Vec<UnitQuaternion<f64>> = Vec::new();
        for r in all {
            if out.iter().all(|x| x.angle_to(&r) > ep.distinct_deg.to_radians()) {
                out.push(r);
            }
        }
        out
    };
    let found = |rotations: Vec<UnitQuaternion<f64>>| {
        (!rotations.is_empty()).then_some(PairEvidence { a, b, inliers: p.inliers, rotations })
    };
    if given.is_empty() {
        return None;
    }
    let pairs = correspondences(ctx, cameras, a, b, points)?;
    if pairs.len() < ctx.params.min_pose_inliers {
        return found(distinct(&mut given.iter().map(|g| g.0)));
    }
    let side = |i: u32| {
        ctx.usable_sensor(i).map_or(0.0, |s| {
            0.5 * (f64::from(ctx.input.sensors[s].width) + f64::from(ctx.input.sensors[s].height))
        })
    };
    // The widest threshold of the verification (θ₀), and the scale of the robust cost at it.
    let theta = ctx.params.pose_threshold_share * 0.5 * (side(a) + side(b));
    let mut starts: Vec<Matrix3<f64>> =
        given.iter().map(|(r, t)| t.cross_matrix() * r.to_rotation_matrix().into_inner()).collect();
    if let Some((map, set)) = plane(&pairs, theta) {
        starts.extend(
            homography::decompose(&map, &pairs, &set)
                .iter()
                .map(|q| q.translation.cross_matrix() * q.rotation),
        );
    }
    let wide = 3.0 * theta;
    let refined: Vec<(Matrix3<f64>, f64)> =
        starts.iter().filter_map(|e| essential::refine_until(e, &pairs, wide, ep.refine_gain)).collect();
    let best = refined.iter().min_by(|x, y| x.1.total_cmp(&y.1))?;
    // The scale of the pair's own errors: six standard deviations of the best fit's.
    let mut errors: Vec<f64> = pairs.iter().filter_map(|q| essential::epipolar_error(&best.0, q)).collect();
    errors.sort_by(f64::total_cmp);
    let scale = (6.0 * 1.4826 * errors.get(errors.len() / 2).copied()?).clamp(0.1 * theta, wide);
    let mut fits: Vec<(Matrix3<f64>, f64)> = refined
        .iter()
        .filter_map(|(e, _)| essential::refine_until(e, &pairs, scale, ep.refine_gain))
        .collect();
    fits.sort_by(|x, y| x.1.total_cmp(&y.1));
    let limit = ep.rival_cost * fits.first()?.1;
    found(distinct(&mut fits.iter().filter(|f| f.1 <= limit).filter_map(|(e, _)| {
        let near = pairs.epipolar_inliers(e, scale, 0)?;
        let q = essential::relative_pose(e, &pairs, &near)?;
        Some(UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(q.rotation)))
    })))
}

/// The triangles of the pairs (`x < y < z`: the indices of the pairs xy, yz, xz).
fn triangles(edges: &[(u32, u32)]) -> Vec<[usize; 3]> {
    let index: BTreeMap<(u32, u32), usize> = edges.iter().enumerate().map(|(k, e)| (*e, k)).collect();
    let mut out = Vec::new();
    for (&(x, y), &xy) in &index {
        for (&(_, z), &yz) in index.range((y, 0)..=(y, u32::MAX)) {
            if let Some(&xz) = index.get(&(x, z)) {
                out.push([xy, yz, xz]);
            }
        }
    }
    out
}

/// The weight of a closure angle (radians): 1 closed, a half at `half_deg`.
fn closure_weight(angle: f64, half_deg: f64) -> f64 {
    let x = angle.to_degrees() / half_deg;
    1.0 / (1.0 + x * x)
}

/// The closure weights of a triangle by its choices: `each(i, j, k, w)` for the hypotheses i, j, k
/// of its pairs xy, yz, xz.
fn closures(t: [&[UnitQuaternion<f64>]; 3], half_deg: f64, mut each: impl FnMut(usize, usize, usize, f64)) {
    for (i, xy) in t[0].iter().enumerate() {
        for (j, yz) in t[1].iter().enumerate() {
            let way = yz * xy;
            for (k, xz) in t[2].iter().enumerate() {
                each(i, j, k, closure_weight(way.angle_to(xz), half_deg));
            }
        }
    }
}

/// The rotation that each pair gives after the vote of the triangles (module documentation, step
/// 2); a triangle whose best closure is wider than `limit_deg` gives nothing.
pub fn choose(pairs: &[PairEvidence], ep: &EvidenceParams, limit_deg: f64) -> Vec<RelativeRotation> {
    let edges: Vec<(u32, u32)> = pairs.iter().map(|p| (p.a, p.b)).collect();
    let mut votes: Vec<Vec<f64>> = pairs.iter().map(|p| vec![0.0; p.rotations.len()]).collect();
    let mut voted = vec![false; pairs.len()];
    let least = closure_weight(limit_deg.to_radians(), ep.closure_deg);
    for t in triangles(&edges) {
        let r = t.map(|k| pairs[k].rotations.as_slice());
        let mut best = r.map(|h| vec![0.0f64; h.len()]);
        closures(r, ep.closure_deg, |i, j, k, w| {
            if w >= least {
                for (b, h) in best.iter_mut().zip([i, j, k]) {
                    b[h] = b[h].max(w);
                }
            }
        });
        for (k, b) in t.into_iter().zip(best) {
            voted[k] = true;
            for (v, w) in votes[k].iter_mut().zip(b) {
                *v += w;
            }
        }
    }
    pairs
        .iter()
        .zip(votes)
        .zip(voted)
        .filter_map(|((p, votes), voted)| {
            let pick = if voted {
                let first = (0..votes.len()).fold(0, |b, k| if votes[k] > votes[b] { k } else { b });
                let rival = (0..votes.len()).filter(|k| *k != first).map(|k| votes[k]).fold(0.0, f64::max);
                (votes[first] > 0.0 && rival <= ep.rival_vote * votes[first]).then_some(first)?
            } else {
                (p.rotations.len() == 1).then_some(0)?
            };
            let weight = f64::from(p.inliers.max(1)).sqrt();
            Some(RelativeRotation { a: p.a, b: p.b, r: p.rotations[pick], weight })
        })
        .collect()
}

/// The evidence of the verified pairs among `images` under `cameras`, one entry per pair of
/// images, by its images.
pub fn pairs(
    ctx: &Ctx<'_>,
    cameras: &BTreeMap<usize, Camera>,
    images: &BTreeSet<u32>,
    ep: &EvidenceParams,
) -> Vec<PairEvidence> {
    let list = pair_list(ctx, images);
    list.par_iter().filter_map(|p| hypotheses(ctx, cameras, p, ep, ep.pair_points)).collect()
}

/// The verified pairs among `images`, one per two images (the first of the input), ascending.
fn pair_list<'a>(ctx: &Ctx<'a>, images: &BTreeSet<u32>) -> Vec<&'a PairIn> {
    let mut out: BTreeMap<(u32, u32), &'a PairIn> = BTreeMap::new();
    for p in &ctx.input.pairs {
        let usable = |i: u32| images.contains(&i) && ctx.usable_sensor(i).is_some();
        if p.a != p.b && usable(p.a) && usable(p.b) && !p.hypotheses.is_empty() {
            out.entry((p.a.min(p.b), p.a.max(p.b))).or_insert(p);
        }
    }
    out.into_values().collect()
}

/// The start calibrations with f and k1 of each sensor moved to where the rotations of its pairs
/// close their triangles best (module documentation, step 3): sensor after sensor, the one with
/// the most images first, on the triangles of images whose sensors are done or this one. First a
/// grid of f, over 0.64 to 1.57 times the start in steps of 12 %, by four values of k1 (where it is
/// free), on a part of the triangles; the closure angle counts three times as wide there, because
/// at [`EvidenceParams::closure_deg`] the closure falls to a quarter within 6 % of the true f. Then
/// halving steps of both terms on all the triangles, the angle narrowing to its stated width.
pub fn calibrate(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    ep: &EvidenceParams,
    seed: u64,
) -> BTreeMap<usize, Camera> {
    let mut cameras = start_cameras(ctx, images);
    let list = pair_list(ctx, images);
    let edges: Vec<(u32, u32)> = list.iter().map(|p| (p.a.min(p.b), p.a.max(p.b))).collect();
    let all = triangles(&edges);
    let mut count: BTreeMap<usize, usize> = BTreeMap::new();
    for i in images {
        if let Some(s) = ctx.usable_sensor(*i) {
            *count.entry(s).or_default() += 1;
        }
    }
    let mut order: Vec<usize> = cameras.keys().copied().collect();
    order.sort_by_key(|s| (std::cmp::Reverse(count.get(s).copied().unwrap_or(0)), *s));
    let mut done: BTreeSet<usize> = BTreeSet::new();
    for s in order {
        done.insert(s);
        let free = ctx.saved_free(s);
        if !free.contains(&FrameTerm::F) {
            continue;
        }
        let sensor_of = |k: usize| [edges[k].0, edges[k].1].map(|i| ctx.usable_sensor(i));
        let mut own: Vec<[usize; 3]> = all
            .iter()
            .copied()
            .filter(|t| {
                let used: BTreeSet<usize> = t.iter().flat_map(|k| sensor_of(*k)).flatten().collect();
                used.contains(&s) && used.is_subset(&done)
            })
            .collect();
        // Even samples over the triangles: the first of an order that the seed mixes.
        own.sort_by_key(|t| (sample::mix_seed(&[seed, t[0] as u64, t[1] as u64, t[2] as u64]), *t));
        own.truncate(ep.calibration_triangles);
        if own.is_empty() {
            continue;
        }
        let Some(start) = cameras.get(&s).copied() else { continue };
        let closure = |terms: FrameTerms, own: &[[usize; 3]], half_deg: f64| -> f64 {
            let Ok(camera) = start.with_terms(terms) else { return 0.0 };
            let mut trial = cameras.clone();
            trial.insert(s, camera);
            mean_closure(&triangle_pairs(ctx, &trial, &list, own, ep), own, half_deg)
        };
        let first = *start.terms();
        let begin = closure(first, &own, ep.closure_deg);
        if begin >= ep.calibration_closed {
            continue;
        }
        let distorted = free.contains(&FrameTerm::K1);
        // The grid, on a part of the triangles at a wide closure.
        let coarse = &own[..own.len().min(ep.calibration_coarse)];
        let bends: &[f64] = if distorted { &[0.0, -0.3, -0.15, 0.15] } else { &[0.0] };
        let (mut at, mut value) = (first, f64::NEG_INFINITY);
        for step in [0i32, -1, 1, -2, 2, -3, 3, -4, 4] {
            for bend in bends {
                let terms = FrameTerms { f: first.f * 1.12f64.powi(step), k1: first.k1 + bend, ..first };
                let v = closure(terms, coarse, 3.0 * ep.closure_deg);
                if v > value {
                    (at, value) = (terms, v);
                }
            }
        }
        // Halving steps on all of them.
        for (level, half_deg) in [2.0, 1.0, 1.0].into_iter().enumerate() {
            let shrink = 0.5f64.powi(level as i32);
            let (df, dk) = (0.06 * shrink, 0.075 * shrink);
            value = closure(at, &own, half_deg * ep.closure_deg);
            for _ in 0..3 {
                let before = at;
                let mut moves = vec![(1.0 - df, 0.0), (1.0 + df, 0.0)];
                if distorted {
                    moves.extend([(1.0, -dk), (1.0, dk)]);
                }
                for (scale, bend) in moves {
                    let terms = FrameTerms { f: at.f * scale, k1: at.k1 + bend, ..at };
                    let v = closure(terms, &own, half_deg * ep.closure_deg);
                    if v > value {
                        (at, value) = (terms, v);
                    }
                }
                if at == before {
                    break;
                }
            }
        }
        if value >= ep.calibration_gain * begin
            && let Ok(camera) = start.with_terms(at)
        {
            tracing::debug!(sensor = s, f = at.f, k1 = at.k1, value, begin, "calibration by closure");
            cameras.insert(s, camera);
        }
    }
    cameras
}

/// The hypotheses of the pairs of some triangles (`own`, by their indices in `list`) under
/// `cameras`.
fn triangle_pairs(
    ctx: &Ctx<'_>,
    cameras: &BTreeMap<usize, Camera>,
    list: &[&PairIn],
    own: &[[usize; 3]],
    ep: &EvidenceParams,
) -> BTreeMap<usize, PairEvidence> {
    let used: Vec<usize> = own.iter().flatten().copied().collect::<BTreeSet<_>>().into_iter().collect();
    used.par_iter()
        .filter_map(|&k| Some((k, hypotheses(ctx, cameras, list[k], ep, ep.calibration_points)?)))
        .collect()
}

/// The mean weight of the best closure of the triangles `own`; one with a pair without evidence
/// counts zero.
fn mean_closure(found: &BTreeMap<usize, PairEvidence>, own: &[[usize; 3]], half_deg: f64) -> f64 {
    let of = |t: &[usize; 3]| -> f64 {
        let (Some(xy), Some(yz), Some(xz)) = (found.get(&t[0]), found.get(&t[1]), found.get(&t[2])) else {
            return 0.0;
        };
        let mut best = 0.0f64;
        closures([&xy.rotations, &yz.rotations, &xz.rotations], half_deg, |_, _, _, w| best = best.max(w));
        best
    };
    own.iter().map(of).sum::<f64>() / own.len() as f64
}

/// A sensor whose published frame calibration does not project its lens: the fisheye model
/// explains its pairs better and gives other rotations ([`unfit_lenses`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnfitLens {
    pub sensor: usize,
    /// The mean closure weight of the sampled triangles under the published frame calibration,
    /// and under the fisheye model at its best focal length (0 to 1).
    pub frame_closure: f64,
    pub fisheye_closure: f64,
    /// That focal length, pixels.
    pub fisheye_f: f64,
    /// The pairs whose rotation under the fisheye model was compared with the published one, and
    /// the median angle between the two, degrees.
    pub pairs: usize,
    pub off_deg: f64,
}

/// The sensors of an adjusted group whose frame model does not project their lens
/// (plans/fv/sparse.md §5.1 "Frame or fisheye for wide lenses", bead pxc-ihf6).
///
/// The adjustment cannot see it: it bends poses, points and distortion until the residuals are
/// small, and the synthetic circular fisheyes came out 11° to 94° off with no radial residual
/// pattern in 5 of 15 components. The pairs can: each rotation comes from its own points, so the
/// triangles of pairs close only under a model that projects the lens. So, for each sensor with
/// the frame model, on a sample of the triangles among its own published images: the closure under
/// the published calibration against that under the equidistant fisheye model with the best focal
/// length of a search. A lens is unfit when the fisheye model closes them well, and
/// [`EvidenceParams::unfit_gain`] times better than the published calibration, and its rotations
/// are not the published ones. The last condition is what makes the model wrong and not only
/// less exact: a wide lens that the frame model covers with its distortion terms gives the same
/// rotations under both.
///
/// A sensor with no triangle is not judged (pairs that are pure rotations have no hypothesis).
pub fn unfit_lenses(ctx: &Ctx<'_>, result: &GroupResult, ep: &EvidenceParams, seed: u64) -> Vec<UnfitLens> {
    let poses: BTreeMap<u32, (usize, UnitQuaternion<f64>)> = result
        .components
        .iter()
        .enumerate()
        .flat_map(|(c, k)| k.images.iter().map(move |p| (p.image, (c, p.pose.rotation))))
        .collect();
    let judge = |s: &SensorResult| -> Option<UnfitLens> {
        let sensor = ctx.input.sensors.get(s.sensor)?;
        if sensor.model != CameraModelKind::Frame {
            return None;
        }
        let camera = |model: CameraModelKind, terms: FrameTerms| {
            let c = Camera::new(model, sensor.width, sensor.height, terms).ok()?;
            Some(BTreeMap::from([(s.sensor, c)]))
        };
        let images: BTreeSet<u32> =
            poses.keys().copied().filter(|i| ctx.usable_sensor(*i) == Some(s.sensor)).collect();
        let mut list = pair_list(ctx, &images);
        list.retain(|p| poses[&p.a].0 == poses[&p.b].0);
        let edges: Vec<(u32, u32)> = list.iter().map(|p| (p.a.min(p.b), p.a.max(p.b))).collect();
        let mut own = triangles(&edges);
        own.sort_by_key(|t| (sample::mix_seed(&[seed, t[0] as u64, t[1] as u64, t[2] as u64]), *t));
        own.truncate(ep.calibration_coarse);
        if own.is_empty() {
            return None;
        }
        let half_deg = 3.0 * ep.closure_deg;
        let published = camera(CameraModelKind::Frame, s.terms)?;
        let frame_closure = mean_closure(&triangle_pairs(ctx, &published, &list, &own, ep), &own, half_deg);
        // A closure is at most 1.
        if ep.unfit_gain * frame_closure > 1.0 {
            return None;
        }
        // The focal length: a grid over the field angle at the image corner from 46° to 200° off
        // the axis, in steps of 12 % (a narrower lens projects alike under both models; on a
        // circular fisheye the corner lies outside the picture), then halving steps. The start
        // principal point: the published one may have moved with the wrong model.
        let corner = 0.5 * f64::from(sensor.width).hypot(f64::from(sensor.height));
        type Tried = (f64, f64, BTreeMap<usize, PairEvidence>);
        let attempt = |f: f64| -> Option<Tried> {
            let terms = FrameTerms { f, cx: sensor.terms.cx, cy: sensor.terms.cy, ..FrameTerms::default() };
            let found = triangle_pairs(ctx, &camera(CameraModelKind::Fisheye, terms)?, &list, &own, ep);
            Some((f, mean_closure(&found, &own, half_deg), found))
        };
        let better = |best: Option<Tried>, f: f64| match (best, attempt(f)) {
            (Some(b), Some(t)) => Some(if t.1 > b.1 { t } else { b }),
            (b, t) => b.or(t),
        };
        let grid = (0..14).map(|k| corner / (0.8 * 1.12f64.powi(k)));
        let mut best = grid.fold(None, better)?;
        for step in [0.06, 0.03, 0.015] {
            let at = best.0;
            best = [1.0 - step, 1.0 + step].into_iter().map(|s| at * s).fold(Some(best), better)?;
        }
        let (fisheye_f, fisheye_closure, found) = best;
        if fisheye_closure < ep.unfit_closure || fisheye_closure < ep.unfit_gain * frame_closure {
            return None;
        }
        let found: Vec<PairEvidence> = found.into_values().collect();
        let mut off: Vec<f64> = choose(&found, ep, half_deg)
            .iter()
            .map(|e| e.r.angle_to(&(poses[&e.b].1 * poses[&e.a].1.inverse())).to_degrees())
            .collect();
        off.sort_by(f64::total_cmp);
        let off_deg = off.get(off.len() / 2).copied()?;
        (off_deg >= ep.unfit_deg).then_some(UnfitLens {
            sensor: s.sensor,
            frame_closure,
            fisheye_closure,
            fisheye_f,
            pairs: off.len(),
            off_deg,
        })
    };
    result.sensors.iter().filter_map(judge).collect()
}
