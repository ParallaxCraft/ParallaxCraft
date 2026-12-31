//! The link decision after the reconstruction (plans/fv/sparse.md §5.5 "Provisional critical
//! links", "Merge with care", "Components"; row M1-06).
//!
//! The reconstruction is built without the provisional links of the match stage, and the starts
//! of one view-graph component are reconstructed apart, each a part with its own frame. This
//! module decides, on that geometry, which parts are one and which provisional links are true:
//!
//! - **Two parts** are judged on their 3D correspondences: a track with a point in both (a
//!   start again, sparse §5.5 "Components"), and the matches of the provisional links between
//!   them mapped to the tracks at their two ends ([`crate::LinkIn`]). Several links between the
//!   same two parts are decided together. A correspondence whose track would correspond to two
//!   tracks of the other part, or whose two tracks share an image, is dropped (sparse §5.5:
//!   "conflicting track correspondences are rejected").
//! - **A loop inside one part** (a provisional link whose two images are in it) is judged on its
//!   matches mapped to the tracks at its two ends, the geometry at each end held fixed: the
//!   fitted similarity takes up the drift along the loop.
//!
//! Each decision is the robust similarity fit with its rank test on one set of correspondences
//! and the held-out rule on a disjoint set ([`parallaxcraft_geometry::similarity`]; every
//! [`crate::params::LinkParams::check_every`]-th correspondence by track id is held out). A
//! point is evidence only when it meets the triangulation angle of a new point, and its
//! tolerance comes from its image accuracies through the projection and the triangulation: the
//! information of each active observation across its ray, at the angular size of a pixel there
//! (so fisheye rays need no depth), scaled by the part's own reprojection spread in units of
//! the stated accuracy (never below 1). The first fit uses each point of the moving part with an
//! isotropic tolerance at the scale of the spreads; the decision uses the tolerances moved by
//! that fit.
//!
//! **Joins.** The accepted decisions between parts are taken in the order of their evidence
//! (most correspondences first) as a spanning forest; each set of joined parts keeps the frame
//! of its largest part. An accepted decision that closes a cycle of parts must be explained by
//! the transform of the forest as its own fit was (its held-out rule on all its
//! correspondences), else it is rejected (sparse §5.5: "a link that the joint solution no
//! longer explains is rejected"). The parts of a set move into one frame (poses and points by
//! the similarity), with one calibration per sensor by the rule of [`crate::end::merge`].
//!
//! **Tracks built again.** The correspondences of an accepted link that its transform explains
//! join their two tracks (the smaller id stays); a join that would put two locations of one
//! image in a track is refused and counted. The reconstruction state moves to the new tracks
//! by observation identity: a point of a joined track keeps the active observations of both,
//! in the images where they were. The decision alone is never a published orientation: the
//! adjustment of the groups runs on the joined parts.
//!
//! **Stationary candidates** (sparse §5.4 "Stationary tracks"). The match stage marks a track
//! that stays at one pixel on one sensor; it takes no part in the reconstruction. On the parts
//! after the joins, a candidate stays, as a selected track of the adjustment, when one scene
//! point explains its observations in the oriented images of a part within the outlier limit of
//! the adjustment, also a point at a great distance (a fixed pixel under a pure translation);
//! else it is removed. The adjustment then treats a candidate that stays as any track.
//!
//! **A link with an unposed end** (an image that no part posed) is then judged on the parts after
//! the joins by an absolute-pose hypothesis of that image from the link's matches to the part's
//! points, fit and check on disjoint tracks: an image whose pose passes in exactly one part
//! joins it, and its links are accepted.
//!
//! **Images with no calibration start** are then tried on the parts after the joins
//! ([`crate::attach`]): one that P4Pf poses in exactly one part joins it.
//!
//! Choices where the plan gives no number or form (pxc-dt93): one round of decisions, after the
//! reconstruction (the plan's bound is two); a held-out correspondence of a pose hypothesis is
//! explained within the outlier limit of the adjustment, and the share of the link check must be
//! explained; an accepted hypothesis moves the image's observations of its correspondences to
//! the part's tracks (not their whole tracks); the transforms of a set are composed along the
//! forest, not solved jointly.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Cholesky, Matrix3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_geometry::similarity::{
    self, Evidence, LinkDecision, Shared, Similarity, SimilarityFit, SimilarityParams,
};
use parallaxcraft_types::Pose;
use serde::{Deserialize, Serialize};

use parallaxcraft_camera::Camera;
use parallaxcraft_geometry::absolute::PoseCorrespondence;
use parallaxcraft_geometry::sample::mix_seed;

use crate::attach::{AttachRecord, attach, insert_sorted};
use crate::grow::checked_pose;
use crate::input::{LinkIn, LinkMatch, ObsIn, SensorStart, SfmInput, TrackIn, WaitMatch, WaitingIn};
use crate::loops::{JointRecord, LoopImage, LoopSet, decide_loops};
use crate::model::{Ctx, Point, PointKey, Recon, camera_ray, pixel_error};
use crate::params::Params;
use crate::{PointRecord, ReconRecord};

/// The outcome of a decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Accepted,
    Rejected,
    /// Too little or undetermined evidence: the links stay provisional and add no connectivity.
    Unresolved,
}

/// The fit of a decision: `x_B = s Q x_A + τ`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitRecord {
    pub scale: f64,
    /// The angle of Q, degrees.
    pub rotation_deg: f64,
    /// The RMS move of the correspondences of frame A under the similarity, over the length of
    /// part B: for a loop, the drift that the loop shows.
    pub move_share: f64,
    /// The RMS whitened residual of the inliers.
    pub rms: f64,
    /// The rank test value.
    pub condition: f64,
    pub inliers: u32,
    /// The deformation floor of a merge decision, radians ([`judge`]): the angle by which two
    /// separately adjusted sub-models are taken to differ beyond the precision of their
    /// observations; zero when the precision alone explains the fit set.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub floor: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// One decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    /// The parts it decides on, as [`decide`] numbers them: A and B (B the larger, whose frame a
    /// join keeps), or one part for a loop or for the pose of an image at the unposed end of its
    /// links (numbered as the parts after the joins).
    pub parts: Vec<u32>,
    /// The oriented images of each of `parts`.
    pub part_images: Vec<u32>,
    /// The provisional links it decides (images a, b); empty for a join through tracks alone.
    pub links: Vec<(u32, u32)>,
    /// Correspondences from tracks with a point in both parts, and from the links' matches.
    pub shared: u32,
    pub matched: u32,
    /// Correspondences dropped: a track that would correspond to two, two tracks that share an
    /// image, or a point under the triangulation angle or with no tolerance.
    pub dropped: u32,
    pub fit_set: u32,
    pub check_set: u32,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitRecord>,
    /// Held-out correspondences: checked, explained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<[u32; 2]>,
    /// A loop of sets decided together ([`crate::loops`]): `parts` are its sets (each by its
    /// first part), `links` the provisional links between its nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<JointRecord>,
}

/// The link-decision record of one round (an immutable artifact of the stage).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkRecord {
    pub round: u32,
    pub decisions: Vec<Decision>,
    /// Provisional links with no decision: images a, b, and why.
    pub open: Vec<(u32, u32, String)>,
    /// Parts before and after the joins.
    pub parts_in: u32,
    pub parts_out: u32,
    /// Track joins done.
    pub tracks_joined: u32,
    /// Track joins refused: the point of either track does not explain the other's
    /// observations within the outlier limit of the adjustment (a loop that drifted more than
    /// the adjustment can close), or the two tracks share an image.
    pub joins_refused: u32,
    /// Stationary candidates of the match stage checked, and removed (sparse §5.4 "Stationary
    /// tracks"); those that stay are selected tracks of the adjustment.
    #[serde(default)]
    pub stationary_candidates: u32,
    #[serde(default)]
    pub stationary_removed: u32,
    /// The images with no calibration start, tried on the parts after the joins
    /// ([`crate::attach`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attached: Vec<AttachRecord>,
}

impl LinkRecord {
    /// Nothing was decided, no link waits, no stationary candidate was checked and no image
    /// with no calibration start was tried.
    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
            && self.open.is_empty()
            && self.stationary_candidates == 0
            && self.attached.is_empty()
    }
}

/// The result of [`decide`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joined {
    pub record: LinkRecord,
    /// When parts or tracks were joined: the input with its tracks built again, and the parts
    /// after the joins (each a finished reconstruction record, in the order of their first
    /// part). `None`: the reconstruction goes on as it is.
    pub joined: Option<(SfmInput, Vec<ReconRecord>)>,
}

/// The calibration of each sensor in the largest part that has it (the last of two of a size):
/// what an image of that sensor in no part is judged with ([`decide_sets_in_loops`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Calibrations(BTreeMap<usize, (usize, Camera)>);

impl Calibrations {
    /// The next part, with its oriented images and its calibrations ([`ReconRecord::cameras`]).
    pub(crate) fn add(&mut self, images: usize, cameras: &BTreeMap<usize, Camera>) {
        for (s, c) in cameras {
            if self.0.get(s).is_none_or(|(n, _)| images >= *n) {
                self.0.insert(*s, (images, *c));
            }
        }
    }
}

/// What the decision on some of the parts of a run knows of the run ([`crate::clusters`]).
#[derive(Debug)]
pub(crate) struct RunOf<'a> {
    /// The number of each of the parts in the run: what the record names them by.
    pub numbers: &'a [u32],
    /// Over every part of the run.
    pub calibrations: &'a Calibrations,
    /// The least id of a track built here ([`crate::input::BUILT_TRACKS`]).
    pub next_track: u32,
}

/// What [`decide_in`] decided.
#[derive(Debug)]
pub(crate) struct Decided {
    pub record: LinkRecord,
    /// The decisions from here on, and [`LinkRecord::attached`], number the parts as they are
    /// after the joins, these alone: from 0 in the order of [`Joins::parts`], or with no join in
    /// the order given.
    pub after: usize,
    pub joins: Option<Joins>,
}

/// The parts and the input after the joins.
#[derive(Debug)]
pub(crate) struct Joins {
    pub input: SfmInput,
    pub parts: Vec<ReconRecord>,
    /// The number in the run of the first part that each was made of.
    pub roots: Vec<u32>,
}

/// A similarity as a map of frames.
pub(crate) fn compose(second: &Similarity, first: &Similarity) -> Similarity {
    Similarity {
        scale: second.scale * first.scale,
        rotation: second.rotation * first.rotation,
        translation: second.rotation * first.translation * second.scale + second.translation,
    }
}

pub(crate) fn inverse(t: &Similarity) -> Similarity {
    let q = t.rotation.inverse();
    Similarity { scale: 1.0 / t.scale, rotation: q, translation: -(q * t.translation) / t.scale }
}

pub(crate) fn identity() -> Similarity {
    Similarity { scale: 1.0, rotation: UnitQuaternion::identity(), translation: Vector3::zeros() }
}

/// A pose of frame A in frame B (`x_B = s Q x_A + τ`): the same camera centre moved, the
/// rotation `R Qᵀ`, and `t' = s t − R Qᵀ τ`.
pub(crate) fn move_pose(t: &Similarity, pose: &Pose) -> Pose {
    let rotation = pose.rotation * t.rotation.inverse();
    Pose { rotation, translation: pose.translation * t.scale - rotation * t.translation }
}

/// What the decisions read of one part: its state, and per track the point that is evidence.
pub(crate) struct PartView {
    pub(crate) recon: Recon,
    /// The reprojection spread of its active observations in units of the stated accuracy,
    /// never below 1 ([`PartView::sigma0`]).
    sigma0: OnceCell<f64>,
    length: OnceCell<f64>,
}

impl PartView {
    pub(crate) fn new(recon: Recon) -> Self {
        Self { recon, sigma0: OnceCell::new(), length: OnceCell::new() }
    }

    pub(crate) fn length(&self) -> f64 {
        *self.length.get_or_init(|| self.recon.length())
    }

    pub(crate) fn sigma0(&self, ctx: &Ctx<'_>) -> f64 {
        *self.sigma0.get_or_init(|| Self::spread(ctx, &self.recon))
    }

    fn spread(ctx: &Ctx<'_>, recon: &Recon) -> f64 {
        let mut sum = 0.0;
        let mut n = 0usize;
        for (key, p) in recon.points.iter().filter(|(_, p)| p.on && p.active.len() >= 2) {
            let Some(&ti) = ctx.track_index.get(&key.0) else { continue };
            for &i in &p.active {
                let (Some(pose), Some(cam), Some(px)) =
                    (recon.poses.get(&i), recon.camera_of(ctx, i), ctx.pixel(ti, i))
                else {
                    continue;
                };
                if let Some(e) = pixel_error(pose, &cam, &p.x, &px) {
                    let w = e / ctx.sigma(ti, i);
                    sum += w * w;
                    n += 1;
                }
            }
        }
        if n > 0 { (sum / n as f64).sqrt().max(1.0) } else { 1.0 }
    }

    /// The point of a track that is evidence: switched on, two or more active observations, and
    /// the triangulation angle of a new point.
    fn point(&self, ctx: &Ctx<'_>, track: u32) -> Option<&Point> {
        let p = self.recon.points.get(&(track, 0))?;
        if !p.on || p.active.len() < 2 {
            return None;
        }
        let angle = self.recon.point_angle(ctx, (track, 0))?;
        (angle >= ctx.params.point_min_angle_deg.to_radians()).then_some(p)
    }

    /// The covariance of a point from its image accuracies: the information of each active
    /// observation across its ray, at the distance of the point and the angular size of a pixel
    /// there.
    fn covariance(&self, ctx: &Ctx<'_>, track: u32, p: &Point) -> Option<Matrix3<f64>> {
        let ti = *ctx.track_index.get(&track)?;
        let sigma0 = self.sigma0(ctx);
        let mut h = Matrix3::zeros();
        for &i in &p.active {
            let (Some(pose), Some(cam), Some(px)) =
                (self.recon.poses.get(&i), self.recon.camera_of(ctx, i), ctx.pixel(ti, i))
            else {
                continue;
            };
            let v = p.x - pose.centre();
            let rho = v.norm();
            let (Some(r0), Some(r1)) =
                (camera_ray(&cam, &px), camera_ray(&cam, &(px + Vector2::new(1.0, 0.0))))
            else {
                continue;
            };
            let pixel_angle = r0.angle(&r1);
            let sd = rho * pixel_angle * ctx.sigma(ti, i) * sigma0;
            if !(rho > 0.0 && sd > 0.0 && sd.is_finite()) {
                continue;
            }
            let d = v / rho;
            h += (Matrix3::identity() - d * d.transpose()) / (sd * sd);
        }
        let c = Cholesky::new(h)?.inverse();
        c.iter().all(|v| v.is_finite()).then_some(c)
    }

    /// The point of a track as evidence ([`PartView::point`]).
    pub(crate) fn point_at(&self, ctx: &Ctx<'_>, track: u32) -> Option<PointAt> {
        let p = self.point(ctx, track)?;
        let covariance = self.covariance(ctx, track, p)?;
        let mut d: Vec<f64> =
            p.active.iter().filter_map(|i| Some((p.x - self.recon.poses.get(i)?.centre()).norm())).collect();
        d.sort_by(f64::total_cmp);
        let depth = d.get(d.len() / 2).copied().unwrap_or(0.0);
        Some(PointAt { x: p.x, covariance, depth })
    }
}

/// A point of a part as evidence of a decision, in the part's own frame: all that a decision
/// reads of it, so a part need not stay in memory beside the others ([`crate::merge`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PointAt {
    pub x: Vector3<f64>,
    pub covariance: Matrix3<f64>,
    /// Its median distance from the cameras of its active observations: the arm at which the
    /// deformation floor acts on it.
    pub depth: f64,
}

/// One correspondence: the track in part A and the track in part B.
pub(crate) type Pair = (u32, u32);

/// A correspondence with its two points, each in its own frame.
pub(crate) type Tolerant = (Pair, PointAt, PointAt);

/// A camera posed in both parts of a decision (overlapping sub-models, [`crate::merge`]): its
/// pose in each, with the standard deviations of its centre (that part's units) and rotation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraPair {
    pub image: u32,
    pub a: CameraAt,
    pub b: CameraAt,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraAt {
    pub pose: Pose,
    pub centre_sd: f64,
    pub rotation_sd: f64,
}

impl CameraAt {
    /// The median distance of its points: its centre's standard deviation is its rotation's
    /// at that distance.
    fn depth(&self) -> f64 {
        self.centre_sd / self.rotation_sd
    }
}

/// The key of a shared camera's evidence (its centre and rotation, on one side of the split):
/// apart from the keys of tracks.
const CAMERA_KEY: u64 = 1 << 63;

/// The evidence of shared cameras, frame A → frame B: the centre's standard deviation is that
/// in B and that in A at the scale `scale` of B over A, together, with the deformation floor
/// `floor` (radians: the rotation's, and at the camera's median point distance in B, the
/// centre's).
fn camera_evidence(cameras: &[CameraPair], scale: f64, floor: f64) -> Vec<[Shared; 2]> {
    cameras
        .iter()
        .map(|c| {
            let key = CAMERA_KEY | u64::from(c.image);
            [
                Shared {
                    key,
                    evidence: Evidence::Centre {
                        a: c.a.pose.centre(),
                        b: c.b.pose.centre(),
                        sd: c.b.centre_sd.hypot(scale * c.a.centre_sd).hypot(floor * c.b.depth()),
                    },
                },
                Shared {
                    key,
                    evidence: Evidence::Rotation {
                        a: c.a.pose.rotation,
                        b: c.b.pose.rotation,
                        sd: c.a.rotation_sd.hypot(c.b.rotation_sd).hypot(floor),
                    },
                },
            ]
        })
        .collect()
}

/// The evidence of the correspondences: frame A → frame B. With a transform the tolerance of
/// the point of A is moved by it; without, it is taken isotropic at the scale `scale`.
fn evidence(pairs: &[Tolerant], transform: Option<&Similarity>, scale: f64) -> Vec<(Pair, Shared)> {
    pairs
        .iter()
        .map(|&((ta, tb), pa, pb)| {
            let ca = pa.covariance;
            let moved = match transform {
                Some(t) => {
                    let q = t.rotation.to_rotation_matrix().into_inner();
                    q * ca * q.transpose() * (t.scale * t.scale)
                }
                None => Matrix3::identity() * (ca.trace() / 3.0 * scale * scale),
            };
            let key = (u64::from(ta) << 32) | u64::from(tb);
            let covariance = pb.covariance + moved;
            ((ta, tb), Shared { key, evidence: Evidence::Point { a: pa.x, b: pb.x, covariance } })
        })
        .collect()
}

/// The point evidence with the deformation floor `floor` (radians): the covariance of each
/// point grows by `(floor · depth)²` in every direction, `depth` that of its track in part B
/// ([`PointAt::depth`]).
fn floored(shared: &[(Pair, Shared)], depth: &BTreeMap<u32, f64>, floor: f64) -> Vec<(Pair, Shared)> {
    shared
        .iter()
        .map(|&(pair, s)| match s.evidence {
            Evidence::Point { a, b, covariance } if floor > 0.0 => {
                let arm = floor * depth.get(&pair.1).copied().unwrap_or(0.0);
                let covariance = covariance + Matrix3::identity() * (arm * arm);
                (pair, Shared { key: s.key, evidence: Evidence::Point { a, b, covariance } })
            }
            _ => (pair, s),
        })
        .collect()
}

/// The median of the whitened norm of a residual with three degrees of freedom (the χ
/// distribution: the square root of the χ²₃ median, 2.36597).
const CHI3_MEDIAN: f64 = 1.538_170_8;

/// The deformation floor of a decision (a variance component, Förstner 1979): the least angle
/// in `[0, max]` with which the median whitened residual of the fit set under `t` is that of a
/// residual its tolerances explain ([`CHI3_MEDIAN`]). Zero when the tolerances alone do; `max`
/// when even it does not (the held-out rule then decides at `max`).
fn deformation_floor(t: &Similarity, max: f64, fit_of: &dyn Fn(f64) -> Vec<Shared>) -> f64 {
    let median = |floor: f64| -> f64 {
        let mut n: Vec<f64> =
            fit_of(floor).iter().filter_map(|s| similarity::whitened_norm(t, &s.evidence)).collect();
        if n.is_empty() {
            return 0.0;
        }
        n.sort_by(f64::total_cmp);
        n[n.len() / 2]
    };
    if max.is_nan() || max <= 0.0 || median(0.0) <= CHI3_MEDIAN {
        return 0.0;
    }
    if median(max) > CHI3_MEDIAN {
        return max;
    }
    // Bisection on the logarithm of the angle: the median falls as the floor grows.
    let (mut lo, mut hi) = (max * 1e-6, max);
    for _ in 0..40 {
        let mid = (lo * hi).sqrt();
        if median(mid) > CHI3_MEDIAN { lo = mid } else { hi = mid }
    }
    hi
}

/// The median distance of points from their centroid.
fn spread(points: &[Vector3<f64>]) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    let c = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let mut d: Vec<f64> = points.iter().map(|p| (p - c).norm()).collect();
    d.sort_by(f64::total_cmp);
    d[d.len() / 2]
}

/// The judgement of one set of correspondences.
pub(crate) struct Judged {
    pub outcome: Outcome,
    pub reason: Option<String>,
    pub transform: Option<Similarity>,
    pub fit: Option<FitRecord>,
    pub held_out: Option<[u32; 2]>,
    pub fit_set: u32,
    pub check_set: u32,
    /// The correspondences with their evidence under the final tolerances.
    pub shared: Vec<(Pair, Shared)>,
    /// The evidence of the fit and of the check (points and cameras), under the final
    /// tolerances.
    pub fit_items: Vec<Shared>,
    pub check_items: Vec<Shared>,
}

/// The decision on the correspondences and shared cameras of parts A and B: every
/// `check_every`-th correspondence (by its place) and every `check_every`-th camera held out.
///
/// `floor_max` (radians; a merge of separately adjusted sub-models, [`crate::merge`]): the
/// tolerances also carry a deformation floor, estimated on the fit set under the first fit
/// ([`deformation_floor`], at most `floor_max`): two sub-models adjusted apart, each with its own
/// copy of the calibration, differ by more than the precision of their observations, most for
/// the most precise points (gopro-415, pxc-lo62: points of many views off by a median 6 of their
/// own standard deviations, points of few views by 2). The fit and the held-out rule then run on
/// those tolerances; a false merge, whose residuals are those of a wrong transform, stays far
/// above any floor up to `floor_max`. `length`: that of part B ([`PartView::length`]).
pub(crate) fn judge(
    length: &dyn Fn() -> f64,
    pairs: &[Tolerant],
    cameras: &[CameraPair],
    params: &SimilarityParams,
    check_every: usize,
    floor_max: Option<f64>,
) -> Judged {
    let check_every = check_every.max(2);
    let split = |shared: &[(Pair, Shared)], cams: &[[Shared; 2]]| -> (Vec<Shared>, Vec<Shared>) {
        let (mut fit, mut check) = (Vec::new(), Vec::new());
        for (k, (_, s)) in shared.iter().enumerate() {
            if k % check_every == check_every - 1 {
                check.push(*s);
            } else {
                fit.push(*s);
            }
        }
        for (k, c) in cams.iter().enumerate() {
            if k % check_every == check_every - 1 {
                check.extend(c);
            } else {
                fit.extend(c);
            }
        }
        (fit, check)
    };
    let mut xa: Vec<Vector3<f64>> = pairs.iter().map(|(_, a, _)| a.x).collect();
    let mut xb: Vec<Vector3<f64>> = pairs.iter().map(|(_, _, b)| b.x).collect();
    if xa.len() < 2 {
        // Too few points for a spread: the shared camera centres.
        xa = cameras.iter().map(|c| c.a.pose.centre()).collect();
        xb = cameras.iter().map(|c| c.b.pose.centre()).collect();
    }
    let (sa, sb) = (spread(&xa), spread(&xb));
    let scale = if sa > 0.0 && sb > 0.0 { sb / sa } else { 1.0 };
    let first = evidence(pairs, None, scale);
    let (fit_first, _) = split(&first, &camera_evidence(cameras, scale, 0.0));
    let mut floor = 0.0;
    let (shared, cams) = match similarity::fit(&fit_first, params) {
        SimilarityFit::Fitted { transform, .. } => {
            let shared = evidence(pairs, Some(&transform), scale);
            if let Some(max) = floor_max {
                let depth: BTreeMap<u32, f64> = pairs.iter().map(|((_, t), _, b)| (*t, b.depth)).collect();
                let fit_of = |f: f64| {
                    split(&floored(&shared, &depth, f), &camera_evidence(cameras, transform.scale, f)).0
                };
                floor = deformation_floor(&transform, max, &fit_of);
                (floored(&shared, &depth, floor), camera_evidence(cameras, transform.scale, floor))
            } else {
                (shared, camera_evidence(cameras, transform.scale, 0.0))
            }
        }
        _ => (first, camera_evidence(cameras, scale, 0.0)),
    };
    let (fit_set, check_set) = split(&shared, &cams);
    let sizes = (fit_set.len() as u32, check_set.len() as u32);
    let decision = similarity::fit_and_check(&fit_set, &check_set, params);
    let fitted = match &decision {
        LinkDecision::Accepted { fit, .. } => Some(fit.clone()),
        LinkDecision::Rejected { .. } => Some(similarity::fit(&fit_set, params)),
        LinkDecision::Unresolved { .. } => None,
    };
    let (transform, fit) = match fitted {
        Some(SimilarityFit::Fitted { transform, inliers, rms, condition }) => {
            let moved: f64 = fit_set
                .iter()
                .chain(&check_set)
                .filter_map(|s| match s.evidence {
                    Evidence::Point { a, .. } => Some((transform.apply(&a) - a).norm_squared()),
                    _ => None,
                })
                .sum::<f64>();
            let n = (fit_set.len() + check_set.len()).max(1) as f64;
            let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
            let length = length();
            let record = FitRecord {
                scale: finite(transform.scale),
                rotation_deg: finite(transform.rotation.angle().to_degrees()),
                move_share: finite(if length > 0.0 { (moved / n).sqrt() / length } else { 0.0 }),
                rms: finite(rms),
                condition: finite(condition),
                inliers: inliers.len() as u32,
                floor,
            };
            (Some(transform), Some(record))
        }
        _ => (None, None),
    };
    let (outcome, reason, held_out) = match decision {
        LinkDecision::Accepted { held_out, .. } => {
            (Outcome::Accepted, None, Some([held_out.count as u32, held_out.explained as u32]))
        }
        LinkDecision::Rejected { reason, held_out } => (
            Outcome::Rejected,
            Some(reason.to_string()),
            Some([held_out.count as u32, held_out.explained as u32]),
        ),
        LinkDecision::Unresolved { reason } => (Outcome::Unresolved, Some(reason.to_string()), None),
    };
    Judged {
        outcome,
        reason,
        transform,
        fit,
        held_out,
        fit_set: sizes.0,
        check_set: sizes.1,
        shared,
        fit_items: fit_set,
        check_items: check_set,
    }
}

/// The point of track `ta` of part A, moved by `t` into the frame of part B, reprojects into the
/// active images of the point of `tb` within the outlier limit of the adjustment (k times the
/// stated accuracy times the part's spread, and the image-size cap), and the point of `tb`,
/// moved back, into those of `ta`.
fn explains(ctx: &Ctx<'_>, a: &PartView, ta: u32, b: &PartView, tb: u32, t: &Similarity) -> bool {
    let within = |v: &PartView, track: u32, x: &Vector3<f64>| {
        let (Some(p), Some(&ti)) = (v.recon.points.get(&(track, 0)), ctx.track_index.get(&track)) else {
            return false;
        };
        let k = ctx.params.outlier_k * v.sigma0(ctx);
        p.active.iter().all(|&i| {
            let (Some(pose), Some(cam), Some(px), Some(&s)) = (
                v.recon.poses.get(&i),
                v.recon.camera_of(ctx, i),
                ctx.pixel(ti, i),
                ctx.image_sensor.get(&i),
            ) else {
                return false;
            };
            pixel_error(pose, &cam, x, &px).is_some_and(|e| e <= (k * ctx.sigma(ti, i)).min(ctx.cap_px(s)))
        })
    };
    let (Some(pa), Some(pb)) = (a.recon.points.get(&(ta, 0)), b.recon.points.get(&(tb, 0))) else {
        return false;
    };
    within(b, tb, &t.apply(&pa.x)) && within(a, ta, &inverse(t).apply(&pb.x))
}

/// The correspondences of a decision with the tolerances of their points: one-to-one, the two
/// tracks of each sharing no image, each point evidence. Returns them and the count dropped.
pub(crate) fn correspondences(
    ctx: &Ctx<'_>,
    a: &PartView,
    b: &PartView,
    candidates: &BTreeSet<Pair>,
) -> (Vec<Tolerant>, u32) {
    let mut uses_a: BTreeMap<u32, u32> = BTreeMap::new();
    let mut uses_b: BTreeMap<u32, u32> = BTreeMap::new();
    for (ta, tb) in candidates {
        *uses_a.entry(*ta).or_default() += 1;
        *uses_b.entry(*tb).or_default() += 1;
    }
    let images = |t: u32| ctx.track_index.get(&t).map(|&ti| &ctx.track_obs[ti]);
    let mut out = Vec::new();
    let mut dropped = 0u32;
    for &(ta, tb) in candidates {
        let one_to_one = uses_a.get(&ta) == Some(&1) && uses_b.get(&tb) == Some(&1);
        let apart = ta == tb
            || match (images(ta), images(tb)) {
                (Some(x), Some(y)) => x.keys().all(|i| !y.contains_key(i)),
                _ => false,
            };
        let points = if one_to_one && apart { a.point_at(ctx, ta).zip(b.point_at(ctx, tb)) } else { None };
        match points {
            Some((pa, pb)) => out.push(((ta, tb), pa, pb)),
            None => dropped += 1,
        }
    }
    (out, dropped)
}

fn find(parent: &mut BTreeMap<u32, u32>, mut x: u32) -> u32 {
    while let Some(&p) = parent.get(&x) {
        if p == x {
            break;
        }
        x = p;
    }
    x
}

/// Decides the provisional links and the joins of the parts of a reconstruction (all starts of
/// all view-graph components, as [`ReconRecord::parts`] gives them, in their order).
pub fn decide(input: &SfmInput, params: &Params, parts: &[ReconRecord]) -> Joined {
    decide_with(input, params, parts, false)
}

/// The base of a continued run on the tracks after the joins: a track whose observations changed
/// (joined, or extended by loop matches) is changed; a base point moves to its track's kept id,
/// and a track that now holds two base points keeps neither as its start value.
fn rebase(base: &mut crate::BaseIn, input: &SfmInput, tracks: &[TrackIn], rep_of: &dyn Fn(u32) -> u32) {
    let before: BTreeMap<u32, &[crate::ObsIn]> =
        input.tracks.iter().map(|t| (t.id, t.obs.as_slice())).collect();
    let old: BTreeSet<u32> = base.changed.iter().map(|&t| rep_of(t)).collect();
    base.changed = tracks
        .iter()
        .filter(|t| old.contains(&t.id) || before.get(&t.id).is_none_or(|o| *o != t.obs.as_slice()))
        .map(|t| t.id)
        .collect();
    let mut points: BTreeMap<u32, usize> = BTreeMap::new();
    for c in &base.components {
        for p in &c.changed {
            *points.entry(rep_of(p.track)).or_default() += 1;
        }
    }
    for c in &mut base.components {
        c.changed.retain(|p| points.get(&rep_of(p.track)) == Some(&1));
        for p in &mut c.changed {
            p.track = rep_of(p.track);
        }
        c.changed.sort_by_key(|p| p.track);
    }
}

/// The reason of a join refused because it would move a kept base.
pub const KEPT_BASES: &str = "joins_kept_bases";

/// The reason of a loop inside a part with kept cameras that is not applied.
pub const LOOP_IN_KEPT_BASE: &str = "loop_in_kept_base";

/// [`decide`], with `keep` for a continued run under `base` = `keep` (plans/fv/sparse.md §5.5
/// "Continuing an orientation"): a join of two parts that both grew from a base
/// ([`ReconRecord::base`]) is refused (it moves one of them; the record names its links), no
/// loop is applied inside such a part or to a set that holds one, and a set never holds two.
/// Under either value a set keeps the frame of its part with kept cameras, the largest such
/// part, so the base keeps its reference and scale anchor.
pub fn decide_with(input: &SfmInput, params: &Params, parts: &[ReconRecord], keep: bool) -> Joined {
    let numbers: Vec<u32> = (0..).take(parts.len()).collect();
    let mut calibrations = Calibrations::default();
    for p in parts {
        calibrations.add(p.poses.len(), &p.cameras(input).unwrap_or_default());
    }
    let run =
        RunOf { numbers: &numbers, calibrations: &calibrations, next_track: crate::input::BUILT_TRACKS };
    let decided = decide_in(input, params, parts, keep, &run);
    Joined { record: decided.record, joined: decided.joins.map(|j| (j.input, j.parts)) }
}

/// [`decide_with`] on some of the parts of a run, with all that a track, a link or a match of a
/// waiting image of `input` joins to them.
pub(crate) fn decide_in(
    input: &SfmInput,
    params: &Params,
    parts: &[ReconRecord],
    keep: bool,
    run: &RunOf<'_>,
) -> Decided {
    let number = |k: usize| run.numbers.get(k).copied().unwrap_or(k as u32);
    let ctx = Ctx::new(input, params);
    let is_base = |k: usize| parts.get(k).is_some_and(|p| !p.base.is_empty());
    let held = |k: usize| keep && is_base(k);
    let sp = params.link.similarity();
    let views: Vec<Option<PartView>> = parts.iter().map(|r| r.recon(input).map(PartView::new)).collect();
    let mut part_of: BTreeMap<u32, usize> = BTreeMap::new();
    for (k, v) in views.iter().enumerate() {
        for &i in v.iter().flat_map(|v| v.recon.poses.keys()) {
            part_of.insert(i, k);
        }
    }
    let mut record = LinkRecord { round: 1, parts_in: parts.len() as u32, ..Default::default() };

    // The candidates of each pair of parts (A < B by index here) and of each loop.
    #[derive(Default)]
    struct Candidates {
        links: Vec<(u32, u32)>,
        shared: BTreeSet<u32>,
        matched: BTreeSet<Pair>,
    }
    let mut between: BTreeMap<(usize, usize), Candidates> = BTreeMap::new();
    let mut track_parts: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (k, v) in views.iter().enumerate() {
        // A part is one component (component 0) until the end sequence splits it.
        for (key, p) in v.iter().flat_map(|v| &v.recon.points) {
            if key.1 == 0 && p.on && p.active.len() >= 2 {
                track_parts.entry(key.0).or_default().push(k);
            }
        }
    }
    for (t, ks) in &track_parts {
        for (n, &p) in ks.iter().enumerate() {
            for &q in &ks[n + 1..] {
                between.entry((p.min(q), p.max(q))).or_default().shared.insert(*t);
            }
        }
    }
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (li, l) in input.links.iter().enumerate() {
        let (Some(&pa), Some(&pb)) = (part_of.get(&l.a), part_of.get(&l.b)) else {
            record.open.push((l.a, l.b, UNPOSED.into()));
            continue;
        };
        if pa == pb {
            loops.push((li, pa));
            continue;
        }
        let c = between.entry((pa.min(pb), pa.max(pb))).or_default();
        c.links.push((l.a, l.b));
        for &(ta, tb) in &l.tracks {
            if ta != tb {
                c.matched.insert(if pa < pb { (ta, tb) } else { (tb, ta) });
            }
        }
    }

    // The decisions between parts, then on the loops.
    struct Taken {
        decision: usize,
        a: usize,
        b: usize,
        transform: Similarity,
        evidence: usize,
        shared: Vec<(Pair, Shared)>,
    }
    let mut taken: Vec<Taken> = Vec::new();
    for ((p, q), c) in &between {
        let (Some(vp), Some(vq)) = (&views[*p], &views[*q]) else { continue };
        // B is the larger part (by oriented images; the lower index on a tie).
        let (a, b, va, vb, flip) = if vq.recon.poses.len() > vp.recon.poses.len() {
            (*p, *q, vp, vq, false)
        } else {
            (*q, *p, vq, vp, true)
        };
        let mut candidates: BTreeSet<Pair> = c.shared.iter().map(|t| (*t, *t)).collect();
        for &(x, y) in &c.matched {
            candidates.insert(if flip { (y, x) } else { (x, y) });
        }
        let (pairs, dropped) = correspondences(&ctx, va, vb, &candidates);
        let mut j = judge(&|| vb.length(), &pairs, &[], &sp, params.link.check_every, None);
        if held(a) && held(b) && j.outcome == Outcome::Accepted {
            j.outcome = Outcome::Rejected;
            j.reason = Some(KEPT_BASES.into());
            j.transform = None;
        }
        let shared_kept = pairs.iter().filter(|((x, y), _, _)| x == y).count() as u32;
        record.decisions.push(Decision {
            parts: vec![number(a), number(b)],
            part_images: vec![va.recon.poses.len() as u32, vb.recon.poses.len() as u32],
            links: c.links.clone(),
            shared: shared_kept,
            matched: pairs.len() as u32 - shared_kept,
            dropped,
            fit_set: j.fit_set,
            check_set: j.check_set,
            outcome: j.outcome,
            reason: j.reason,
            fit: j.fit,
            held_out: j.held_out,
            joint: None,
        });
        if let (Outcome::Accepted, Some(t)) = (j.outcome, j.transform) {
            taken.push(Taken {
                decision: record.decisions.len() - 1,
                a,
                b,
                transform: t,
                evidence: pairs.len(),
                shared: j.shared,
            });
        }
    }
    let mut loop_joins: Vec<(usize, Vec<(Pair, Shared)>)> = Vec::new();
    for &(li, p) in &loops {
        let Some(v) = &views[p] else { continue };
        let l = &input.links[li];
        if held(p) {
            record.open.push((l.a, l.b, LOOP_IN_KEPT_BASE.into()));
            continue;
        }
        let candidates: BTreeSet<Pair> = l.tracks.iter().copied().filter(|(x, y)| x != y).collect();
        let (pairs, dropped) = correspondences(&ctx, v, v, &candidates);
        let j = judge(&|| v.length(), &pairs, &[], &sp, params.link.check_every, None);
        record.decisions.push(Decision {
            parts: vec![number(p)],
            part_images: vec![v.recon.poses.len() as u32],
            links: vec![(l.a, l.b)],
            shared: 0,
            matched: pairs.len() as u32,
            dropped,
            fit_set: j.fit_set,
            check_set: j.check_set,
            outcome: j.outcome,
            reason: j.reason,
            fit: j.fit,
            held_out: j.held_out,
            joint: None,
        });
        if j.outcome == Outcome::Accepted {
            loop_joins.push((p, j.shared));
        }
    }

    // The forest of joins: strongest evidence first; a cycle must be explained by the forest.
    taken.sort_by(|x, y| {
        y.evidence.cmp(&x.evidence).then((x.a.min(x.b), x.a.max(x.b)).cmp(&(y.a.min(y.b), y.a.max(y.b))))
    });
    let mut set: Vec<usize> = (0..parts.len()).collect();
    fn root(set: &[usize], mut x: usize) -> usize {
        while set[x] != x {
            x = set[x];
        }
        x
    }
    let mut edges: Vec<(usize, usize, Similarity)> = Vec::new();
    let mut cycles: Vec<usize> = Vec::new();
    // A set holds one part with kept cameras at most (`keep`): a join of two such sets is refused.
    let mut holds: Vec<bool> = (0..parts.len()).map(held).collect();
    let mut refused: BTreeSet<usize> = BTreeSet::new();
    for (k, t) in taken.iter().enumerate() {
        let (ra, rb) = (root(&set, t.a), root(&set, t.b));
        if ra == rb {
            cycles.push(k);
        } else if holds[ra] && holds[rb] {
            let d = &mut record.decisions[t.decision];
            d.outcome = Outcome::Rejected;
            d.reason = Some(KEPT_BASES.into());
            refused.insert(k);
        } else {
            set[ra.max(rb)] = ra.min(rb);
            holds[ra.min(rb)] = holds[ra] || holds[rb];
            edges.push((t.a, t.b, t.transform));
        }
    }
    // Each set keeps the frame of its largest part with kept cameras, else of its largest part
    // (the lowest index on a tie).
    let size = |k: usize| (is_base(k), views[k].as_ref().map_or(0, |v| v.recon.poses.len()));
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for k in 0..parts.len() {
        members.entry(root(&set, k)).or_default().push(k);
    }
    let mut to_root: BTreeMap<usize, Similarity> = BTreeMap::new();
    let mut frame_of: BTreeMap<usize, usize> = BTreeMap::new();
    for list in members.values() {
        let Some(&keep) = list.iter().max_by(|x, y| size(**x).cmp(&size(**y)).then(y.cmp(x))) else {
            continue;
        };
        to_root.insert(keep, identity());
        let mut grew = true;
        while grew {
            grew = false;
            for (a, b, t) in &edges {
                match (to_root.get(a).copied(), to_root.get(b).copied()) {
                    (None, Some(tb)) => {
                        to_root.insert(*a, compose(&tb, t));
                        grew = true;
                    }
                    (Some(ta), None) => {
                        to_root.insert(*b, compose(&ta, &inverse(t)));
                        grew = true;
                    }
                    _ => {}
                }
            }
        }
        for &k in list {
            frame_of.insert(k, keep);
        }
    }
    let mut accepted: Vec<&Taken> = Vec::new();
    for (k, t) in taken.iter().enumerate() {
        if refused.contains(&k) {
            continue;
        }
        if !cycles.contains(&k) {
            accepted.push(t);
            continue;
        }
        let (Some(ta), Some(tb)) = (to_root.get(&t.a), to_root.get(&t.b)) else { continue };
        let forest = compose(&inverse(tb), ta);
        let all: Vec<Shared> = t.shared.iter().map(|(_, s)| *s).collect();
        let h = similarity::held_out(&forest, &all, &sp);
        if (h.explained as f64) < sp.held_out_share * h.count as f64 {
            let d = &mut record.decisions[t.decision];
            d.outcome = Outcome::Rejected;
            d.reason = Some("cycle_not_explained".into());
        } else {
            accepted.push(t);
        }
    }
    // The loops of the sets that the decisions of two parts left apart ([`crate::loops`]).
    // Under `keep` a set with kept cameras is not moved by a loop: it is left out of them.
    let kept_sets: Vec<usize> =
        members.iter().filter(|(_, l)| l.iter().any(|&k| held(k))).map(|(key, _)| *key).collect();
    let kept_sets: BTreeMap<usize, Vec<usize>> =
        kept_sets.into_iter().filter_map(|key| members.remove_entry(&key)).collect();
    let loop_joins_of_sets =
        decide_sets_in_loops(&ctx, run, &views, &mut members, &mut to_root, &mut frame_of, &mut record);
    members.extend(kept_sets);
    let after = record.decisions.len();
    let candidates = input.tracks.iter().filter(|t| t.stationary).count() as u32;
    record.stationary_candidates = candidates;
    // Images waiting for a start, and links with an unposed end, are decided on the parts after
    // the joins.
    let waiting = !input.waiting.is_empty() || record.open.iter().any(|(_, _, why)| why == UNPOSED);
    let looped = !loop_joins_of_sets.is_empty();
    if accepted.is_empty() && loop_joins.is_empty() && candidates == 0 && !waiting && !looped {
        record.parts_out = record.parts_in;
        return Decided { record, after, joins: None };
    }

    // Tracks built again from the accepted correspondences whose points explain each other's
    // observations in the joined frame (a loop: in its own frame, the drift not taken up).
    let mut joins: BTreeSet<Pair> = BTreeSet::new();
    let mut try_join = |a: &PartView, b: &PartView, t: &Similarity, list: &[(Pair, Shared)]| {
        for ((x, y), _) in list {
            if x == y {
                continue;
            }
            if explains(&ctx, a, *x, b, *y, t) {
                joins.insert(((*x).min(*y), (*x).max(*y)));
            } else {
                record.joins_refused += 1;
            }
        }
    };
    for t in &accepted {
        let (Some(va), Some(vb), Some(ra), Some(rb)) =
            (&views[t.a], &views[t.b], to_root.get(&t.a), to_root.get(&t.b))
        else {
            continue;
        };
        try_join(va, vb, &compose(&inverse(rb), ra), &t.shared);
    }
    for (p, list) in &loop_joins {
        if let Some(v) = &views[*p] {
            try_join(v, v, &identity(), list);
        }
    }
    // The pairs of tracks of the links of a joined loop that its solution explains.
    for (x, y) in loop_joins_of_sets.iter().flat_map(|j| j.tracks.iter().copied()) {
        if x != y {
            joins.insert((x.min(y), x.max(y)));
        }
    }
    let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
    let mut seen: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let images_of = |t: u32| -> BTreeSet<u32> {
        ctx.track_index.get(&t).map(|&ti| ctx.track_obs[ti].keys().copied().collect()).unwrap_or_default()
    };
    for &(x, y) in &joins {
        let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
        if rx == ry {
            continue;
        }
        let ix = seen.remove(&rx).unwrap_or_else(|| images_of(rx));
        let iy = seen.remove(&ry).unwrap_or_else(|| images_of(ry));
        if !ix.is_disjoint(&iy) {
            record.joins_refused += 1;
            seen.insert(rx, ix);
            seen.insert(ry, iy);
            continue;
        }
        let (keep, gone) = (rx.min(ry), rx.max(ry));
        parent.insert(gone, keep);
        parent.insert(keep, keep);
        seen.insert(keep, ix.union(&iy).copied().collect());
        record.tracks_joined += 1;
    }
    if accepted.is_empty() && record.tracks_joined == 0 && candidates == 0 && !waiting && !looped {
        // Loops accepted with every join refused: nothing changes.
        record.parts_out = record.parts_in;
        return Decided { record, after, joins: None };
    }
    let mut rep: BTreeMap<u32, u32> = BTreeMap::new();
    for t in parent.keys().copied().collect::<Vec<_>>() {
        let r = find(&mut parent, t);
        if r != t {
            rep.insert(t, r);
        }
    }
    let rep_of = |t: u32| rep.get(&t).copied().unwrap_or(t);

    // The parts after the joins: each set moved into the frame of its largest part.
    // (A rejected cycle edge changes no set: its two parts are joined by the forest.) The images
    // of a set: those its parts oriented, and those given to its parts that no part oriented,
    // each in the first set that has it (the last start of a component holds every image of
    // the component, an earlier start only those given to it), so the sets are apart.
    let posed_anywhere: BTreeSet<u32> = parts.iter().flat_map(|p| p.poses.iter().map(|(i, _)| *i)).collect();
    let mut claimed: BTreeSet<u32> = BTreeSet::new();
    let mut out_keys: Vec<usize> = Vec::new();
    let mut refits: Vec<Vec<u32>> = Vec::new();
    let mut out: Vec<(ReconRecord, f64)> = members
        .iter()
        .filter_map(|(key, list)| {
            let mut images: BTreeSet<u32> =
                list.iter().flat_map(|&k| parts[k].poses.iter().map(|(i, _)| *i)).collect();
            for &k in list {
                images.extend(
                    parts[k].images.iter().filter(|i| !posed_anywhere.contains(i) && !claimed.contains(i)),
                );
            }
            claimed.extend(images.iter().copied());
            // The spread of the set: that of its widest part.
            let sigma0 =
                list.iter().filter_map(|&k| views[k].as_ref()).map(|v| v.sigma0(&ctx)).fold(1.0, f64::max);
            let (joined, refit) =
                join_parts(&ctx, parts, &views, list, images, &frame_of, &to_root, &rep_of)?;
            out_keys.push(*key);
            refits.push(refit);
            Some((joined, sigma0))
        })
        .collect();
    // The images that a joined loop posed join the record of its set.
    for j in &loop_joins_of_sets {
        let Some(at) = out_keys.iter().position(|k| *k == j.root) else { continue };
        for (u, pose) in &j.images {
            for (other, _) in out.iter_mut() {
                other.images.retain(|i| i != u);
                other.not_oriented.retain(|(i, _)| i != u);
            }
            add_image(input, &mut out[at].0, *u, *pose);
            refits[at].push(*u);
        }
    }
    let stays = if candidates > 0 { stationary_check(input, params, &out) } else { BTreeSet::new() };
    record.stationary_removed = candidates - stays.len() as u32;

    // The tracks built again: joined tracks under the kept id, the stationary candidates that
    // stay as selected tracks, the others removed.
    let kept: BTreeSet<u32> = rep.values().copied().collect();
    let mut merged: BTreeMap<u32, Vec<crate::ObsIn>> = BTreeMap::new();
    for t in &input.tracks {
        let r = rep_of(t.id);
        if r != t.id || kept.contains(&t.id) {
            // An observation of another track joined to this one is not in this id's track of
            // the matches product.
            let moved = r != t.id;
            merged
                .entry(r)
                .or_default()
                .extend(t.obs.iter().map(|o| crate::ObsIn { added: o.added || moved, ..*o }));
        }
    }
    let tracks: Vec<TrackIn> = input
        .tracks
        .iter()
        .filter(|t| rep_of(t.id) == t.id && (!t.stationary || stays.contains(&t.id)))
        .map(|t| match merged.remove(&t.id) {
            Some(mut obs) => {
                obs.sort_by_key(|o| o.image);
                TrackIn { obs, ..t.clone() }
            }
            None if t.stationary => TrackIn { selected: true, stationary: false, ..t.clone() },
            None => t.clone(),
        })
        .collect();
    let mut tracks = tracks;
    extend_by_loop_matches(&mut tracks, &loop_joins_of_sets, &rep_of, run.next_track);
    let accepted_links: BTreeSet<(u32, u32)> = record
        .decisions
        .iter()
        .filter(|d| d.outcome == Outcome::Accepted)
        .flat_map(|d| d.links.iter().copied())
        .collect();
    // The candidate matches of the images with no start, on the tracks after the joins.
    let waiting: Vec<WaitingIn> = input
        .waiting
        .iter()
        .map(|w| {
            let mut matches: Vec<WaitMatch> =
                w.matches.iter().map(|m| WaitMatch { track: rep_of(m.track), ..*m }).collect();
            matches.sort_by_key(|m| (m.location, m.track));
            matches.dedup_by_key(|m| (m.location, m.track));
            WaitingIn { image: w.image, matches }
        })
        .collect();
    // The links not accepted stay, on the tracks after the joins.
    let links: Vec<LinkIn> = input
        .links
        .iter()
        .filter(|l| !accepted_links.contains(&(l.a, l.b)))
        .map(|l| LinkIn {
            tracks: l.tracks.iter().map(|&(a, b)| (rep_of(a), rep_of(b))).collect(),
            ..l.clone()
        })
        .collect();
    let mut loop_pairs: Vec<(u32, u32)> = input.loop_pairs.clone();
    loop_pairs.extend(loop_joins_of_sets.iter().flat_map(|j| j.pairs.iter().copied()));
    loop_pairs.sort_unstable();
    loop_pairs.dedup();
    let mut rebuilt = SfmInput { tracks, links, waiting, loop_pairs, ..input.clone() };
    if let Some(base) = rebuilt.base.as_mut() {
        rebase(base, input, &rebuilt.tracks, &rep_of);
    }
    for ((r, _), refit) in out.iter_mut().zip(&refits) {
        if !refit.is_empty() {
            refit_joined(&rebuilt, params, r, refit);
        }
    }
    let spreads: Vec<f64> = out.iter().map(|(_, s)| *s).collect();
    let mut out: Vec<ReconRecord> = out.into_iter().map(|(r, _)| r).collect();
    let posed = pose_unposed_ends(&mut rebuilt, params, &mut out, &spreads, &mut record);
    rebuilt.links.retain(|l| !posed.contains(&(l.a, l.b)));
    record.attached = attach(&mut rebuilt, params, &mut out);
    record.parts_out = out.len() as u32;
    let attached = record.attached.iter().any(|r| r.part.is_some());
    if accepted.is_empty()
        && record.tracks_joined == 0
        && candidates == 0
        && !attached
        && posed.is_empty()
        && !looped
    {
        // Images with no start tried and links with an unposed end decided, none joined:
        // nothing changes.
        record.parts_out = record.parts_in;
        return Decided { record, after, joins: None };
    }
    let roots = out_keys.into_iter().map(number).collect();
    Decided { record, after, joins: Some(Joins { input: rebuilt, parts: out, roots }) }
}

/// Parts that no decision changed, as a join elsewhere in the run leaves them: an image that no
/// part oriented is in the first part that has it, so their images are apart ([`decide_in`]).
pub(crate) fn apart(parts: &mut [ReconRecord]) {
    let posed: BTreeSet<u32> = parts.iter().flat_map(|p| p.poses.iter().map(|(i, _)| *i)).collect();
    let mut claimed: BTreeSet<u32> = BTreeSet::new();
    for p in parts {
        let own: BTreeSet<u32> = p.poses.iter().map(|(i, _)| *i).collect();
        p.images.retain(|i| own.contains(i) || (!posed.contains(i) && claimed.insert(*i)));
        p.not_oriented.retain(|(i, _)| !own.contains(i) && p.images.binary_search(i).is_ok());
    }
}

/// A loop of sets that passed ([`crate::loops`]), as the joins apply it: the set that keeps its
/// frame (its key in `members`), the images it posed, the pairs of tracks of its links, and the
/// matches of its links (images a, b of the link) that its solution explains.
struct LoopApplied {
    root: usize,
    pairs: Vec<(u32, u32)>,
    images: Vec<(u32, Pose)>,
    tracks: Vec<(u32, u32)>,
    free: Vec<(u32, u32, LinkMatch)>,
}

/// The loops of the sets after the joins and the images that no part posed
/// ([`crate::loops`]): each is a decision of the record; a loop that passes moves its sets into
/// the frame of its largest set (`members`, `to_root` and `frame_of` updated).
fn decide_sets_in_loops(
    ctx: &Ctx<'_>,
    run: &RunOf<'_>,
    views: &[Option<PartView>],
    members: &mut BTreeMap<usize, Vec<usize>>,
    to_root: &mut BTreeMap<usize, Similarity>,
    frame_of: &mut BTreeMap<usize, usize>,
    record: &mut LinkRecord,
) -> Vec<LoopApplied> {
    let input = ctx.input;
    if input.links.is_empty() && members.len() < 2 {
        return vec![];
    }
    let mut sets: Vec<LoopSet> = Vec::new();
    for (key, list) in members.iter() {
        let mut set = LoopSet {
            key: *key,
            poses: BTreeMap::new(),
            cameras: BTreeMap::new(),
            active: BTreeMap::new(),
            depth: BTreeMap::new(),
            sigma0: 1.0,
        };
        let mut depths: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for &k in list {
            let Some(v) = &views[k] else { continue };
            let t = to_root.get(&k).copied().unwrap_or(identity());
            for (i, pose) in &v.recon.poses {
                set.poses.insert(*i, move_pose(&t, pose));
                if let Some(c) = v.recon.camera_of(ctx, *i) {
                    set.cameras.insert(*i, c);
                }
            }
            for ((track, component), p) in &v.recon.points {
                if *component != 0 || !p.on || p.active.len() < 2 {
                    continue;
                }
                set.active.entry(*track).or_default().extend(p.active.iter().copied());
                for &i in &p.active {
                    if let Some(pose) = v.recon.poses.get(&i) {
                        depths.entry(i).or_default().push((p.x - pose.centre()).norm() * t.scale);
                    }
                }
            }
            set.sigma0 = set.sigma0.max(v.sigma0(ctx));
        }
        for (i, mut d) in depths {
            d.sort_by(f64::total_cmp);
            set.depth.insert(i, d[d.len() / 2]);
        }
        if !set.poses.is_empty() {
            sets.push(set);
        }
    }
    let posed: BTreeSet<u32> = sets.iter().flat_map(|s| s.poses.keys().copied()).collect();
    let waiting: BTreeSet<u32> = input.waiting.iter().map(|w| w.image).collect();
    let mut images: Vec<LoopImage> = Vec::new();
    for im in &input.images {
        if posed.contains(&im.id) || waiting.contains(&im.id) {
            continue;
        }
        let Some(s) = ctx.usable_sensor(im.id) else { continue };
        // The sensor's calibration in the largest part that has it, else its start.
        let adjusted = run.calibrations.0.get(&s).map(|(_, c)| *c);
        let sensor = &input.sensors[s];
        let camera =
            adjusted.or_else(|| Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms).ok());
        if let Some(camera) = camera {
            images.push(LoopImage { image: im.id, camera, sigma0: 1.0 });
        }
    }
    if sets.len() + images.len() < 3 {
        return vec![];
    }
    let mut applied = Vec::new();
    for o in decide_loops(ctx, &sets, &images, &input.links) {
        let part_images: Vec<u32> = o
            .record
            .sets
            .iter()
            .map(|key| sets.iter().find(|s| s.key as u32 == *key).map_or(0, |s| s.poses.len() as u32))
            .collect();
        let outcome = if o.accepted.is_some() {
            Outcome::Accepted
        } else if o.unresolved {
            Outcome::Unresolved
        } else {
            Outcome::Rejected
        };
        let named: Vec<u32> =
            o.record.sets.iter().map(|&k| run.numbers.get(k as usize).copied().unwrap_or(k)).collect();
        record.decisions.push(Decision {
            parts: named.clone(),
            part_images,
            links: o.links.clone(),
            shared: 0,
            matched: o.matched,
            dropped: o.dropped,
            fit_set: o.fit_set,
            check_set: o.check_set,
            outcome,
            reason: o.reason.clone(),
            fit: None,
            held_out: o.held_out,
            joint: Some(JointRecord { sets: named, ..o.record.clone() }),
        });
        let Some(j) = o.accepted else { continue };
        let root = sets[j.root].key;
        let Some(keep) = frame_of.get(&root).copied() else { continue };
        for (s, t) in &j.sets {
            let key = sets[*s].key;
            let Some(list) = members.remove(&key) else { continue };
            for &k in &list {
                let before = to_root.get(&k).copied().unwrap_or(identity());
                to_root.insert(k, compose(t, &before));
                frame_of.insert(k, keep);
            }
            members.entry(root).or_default().extend(list);
        }
        record.open.retain(|(a, b, _)| !o.links.contains(&(*a, *b)));
        applied.push(LoopApplied {
            root,
            pairs: j.pairs.clone(),
            images: j.images.clone(),
            tracks: j.tracks.clone(),
            free: j
                .free
                .iter()
                .map(|&(l, m)| (input.links[l].a, input.links[l].b, input.links[l].free[m]))
                .collect(),
        });
    }
    applied
}

/// Adds image `u` at `pose` to `part` (its observations become active when the adjustment
/// triangulates its tracks again).
fn add_image(input: &SfmInput, part: &mut ReconRecord, u: u32, pose: Pose) {
    insert_sorted(&mut part.images, u);
    part.poses.retain(|(i, _)| *i != u);
    part.poses.push((u, pose));
    part.poses.sort_by_key(|(i, _)| *i);
    if let Some(s) = input.images.iter().find(|i| i.id == u).map(|i| i.sensor)
        && !part.sensors.iter().any(|(x, _)| *x == s)
    {
        part.sensors.push((s, input.sensors[s].terms));
        part.sensors.sort_by_key(|(x, _)| *x);
    }
    part.not_oriented.retain(|(i, _)| *i != u);
}

/// The matches of the links of joined loops that their solution explains, on the tracks after
/// the joins: a match with one end in a selected track adds its other end to that track (when
/// the track has no observation in that image). A match of two locations in no selected track is
/// a new track of its two images ([`crate::input::BUILT_TRACKS`]): the tracks are built again
/// from the accepted matches (plans/fv/sparse.md §5.5 "Provisional critical links"), and a step
/// of the loop that only such matches hold would otherwise have no point and leave its length a
/// null direction of the group's end sequence (pxc-616h: the M1 corridor's step 25|26, 319
/// matches and no track, lost all 28 photos).
fn extend_by_loop_matches(
    tracks: &mut Vec<TrackIn>,
    applied: &[LoopApplied],
    rep_of: &dyn Fn(u32) -> u32,
    first: u32,
) {
    let index: BTreeMap<u32, usize> = tracks.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
    let mut next = crate::input::next_built_track(tracks).max(first);
    let mut built: Vec<TrackIn> = Vec::new();
    for (a, b, m) in applied.iter().flat_map(|j| j.free.iter()) {
        let (track, image, pixel, scale, location) = match (m.track_a, m.track_b) {
            (Some(t), None) => (rep_of(t), *b, m.pixel_b, m.scale_b, m.location_b),
            (None, Some(t)) => (rep_of(t), *a, m.pixel_a, m.scale_a, m.location_a),
            (None, None) => {
                let mut obs = vec![
                    ObsIn {
                        image: *a,
                        pixel: m.pixel_a,
                        scale: m.scale_a,
                        location: m.location_a,
                        added: true,
                    },
                    ObsIn {
                        image: *b,
                        pixel: m.pixel_b,
                        scale: m.scale_b,
                        location: m.location_b,
                        added: true,
                    },
                ];
                obs.sort_by_key(|o| o.image);
                built.push(TrackIn { id: next, selected: true, obs, stationary: false });
                next += 1;
                continue;
            }
            _ => continue,
        };
        let Some(&k) = index.get(&track) else { continue };
        let t = &mut tracks[k];
        if t.obs.iter().any(|o| o.image == image) {
            continue;
        }
        t.obs.push(ObsIn { image, pixel, scale, location, added: true });
        t.obs.sort_by_key(|o| o.image);
    }
    tracks.extend(built);
}

/// The reason of a provisional link with an end that no part posed.
const UNPOSED: &str = "an_end_has_no_pose";

/// The seed of the pose hypotheses, mixed with the image and the part.
const POSE_SEED: u64 = 0x6c69_6e6b;

/// The hypothesis of an image at the unposed end of links to one part.
struct Hypothesis {
    matched: u32,
    dropped: u32,
    fit_set: u32,
    check_set: u32,
    outcome: Outcome,
    reason: Option<String>,
    held_out: Option<[u32; 2]>,
    pose: Option<Pose>,
    /// (Track of the part's point, track of the image's observation) of each correspondence.
    joins: Vec<(u32, u32)>,
}

/// The absolute-pose hypothesis of image `u` from the matches of `links` to the points of
/// `part`, whose spread is `sigma0`.
fn hypothesis(
    ctx: &Ctx<'_>,
    part: Option<&Recon>,
    u: u32,
    links: &[&LinkIn],
    sigma0: f64,
    seed: u64,
) -> Hypothesis {
    let p = ctx.params;
    let mut h = Hypothesis {
        matched: 0,
        dropped: 0,
        fit_set: 0,
        check_set: 0,
        outcome: Outcome::Unresolved,
        reason: None,
        held_out: None,
        pose: None,
        joins: vec![],
    };
    let unresolved = |mut h: Hypothesis, why: String| {
        h.reason = Some(why);
        h
    };
    let Some(part) = part else { return unresolved(h, "the part has no state".into()) };
    let Some(&s) = ctx.image_sensor.get(&u) else { return unresolved(h, "no_sensor".into()) };
    let sensor = &ctx.input.sensors[s];
    let camera = match part.cameras.get(&s) {
        Some(c) => *c,
        None => {
            if let SensorStart::NoFocalLength { reason } = &sensor.start {
                return unresolved(h, format!("no_focal_length: {reason}"));
            }
            match Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms) {
                Ok(c) => c,
                Err(e) => return unresolved(h, format!("calibration_not_usable: {e}")),
            }
        }
    };
    // The correspondences, in the order of the part's tracks: a track of the part or of the
    // image in two of them gives none.
    let mut list: Vec<(u32, u32)> = links
        .iter()
        .flat_map(|l| l.tracks.iter().map(move |&(ta, tb)| if l.a == u { (tb, ta) } else { (ta, tb) }))
        .collect();
    list.sort_unstable();
    list.dedup();
    h.matched = list.len() as u32;
    let mut uses: BTreeMap<u32, u32> = BTreeMap::new();
    for &(tp, tu) in &list {
        *uses.entry(tp).or_default() += 1;
        if tu != tp {
            *uses.entry(tu).or_default() += 1;
        }
    }
    let min_angle = p.point_min_angle_deg.to_radians();
    let mut corr: Vec<(PoseCorrespondence, f64, (u32, u32))> = Vec::new();
    for &(tp, tu) in &list {
        if uses[&tp] > 1 || uses[&tu] > 1 {
            continue;
        }
        let key = (tp, 0);
        let Some(point) =
            part.points.get(&key).filter(|q| q.on && q.active.len() >= 2 && !q.active.contains(&u))
        else {
            continue;
        };
        if !part.point_angle(ctx, key).is_some_and(|a| a >= min_angle) {
            continue;
        }
        let Some(&ti) = ctx.track_index.get(&tu) else { continue };
        let Some(&oi) = ctx.track_obs[ti].get(&u) else { continue };
        let o = &ctx.input.tracks[ti].obs[oi];
        let pixel = Vector2::new(o.pixel[0], o.pixel[1]);
        let Some(ray) = camera_ray(&camera, &pixel) else { continue };
        let limit = (p.outlier_k * sigma0 * ctx.sigma(ti, u)).min(ctx.cap_px(s));
        corr.push((PoseCorrespondence { ray, pixel, point: point.x }, limit, (tp, tu)));
    }
    h.dropped = h.matched - corr.len() as u32;
    // Fit and check on disjoint tracks: every n-th by the part's track id is held out.
    let every = p.link.check_every.max(2);
    let (mut fit, mut check) = (Vec::new(), Vec::new());
    for (k, c) in corr.iter().enumerate() {
        if k % every == every - 1 { check.push(c) } else { fit.push(c.0) }
    }
    (h.fit_set, h.check_set) = (fit.len() as u32, check.len() as u32);
    if fit.len() < p.min_pose_inliers || check.len() < p.link.held_out_min {
        let why = format!("too_few_correspondences ({} fit, {} check)", fit.len(), check.len());
        return unresolved(h, why);
    }
    let pose = match checked_pose(ctx, &camera, s, &fit, part.length(), seed, None) {
        Ok((pose, _)) => pose,
        Err(why) => {
            h.outcome = Outcome::Rejected;
            h.reason = Some(format!("absolute_pose: {why}"));
            return h;
        }
    };
    let explained = check
        .iter()
        .filter(|(c, limit, _)| pixel_error(&pose, &camera, &c.point, &c.pixel).is_some_and(|e| e <= *limit))
        .count();
    h.held_out = Some([check.len() as u32, explained as u32]);
    if (explained as f64) < p.link.held_out_share * check.len() as f64 {
        h.outcome = Outcome::Rejected;
        h.reason = Some("held_out_not_explained".into());
        return h;
    }
    h.outcome = Outcome::Accepted;
    h.pose = Some(pose);
    h.joins = corr.iter().map(|c| c.2).collect();
    h
}

/// The provisional links with one end posed in a part and the other end in none (sparse §5.5
/// "Provisional critical links"): the hypothesis is an absolute pose of the image at the unposed
/// end by the solver of growth, from the links' matches to the points of the part, which were
/// built without the links. Fit and check use disjoint tracks (every
/// [`crate::params::LinkParams::check_every`]-th by track id is held out); the pose passes the
/// pose-validity rule of growth on the fit set and must explain the held-out set (the share of
/// the link check) within the outlier limit of the adjustment (k times the stated accuracy times
/// the part's spread, and the image-size cap). An image whose pose passes in exactly one part
/// joins it: its links are accepted, and its observation of each correspondence moves to the
/// track of the part's point (the tracks built again from the accepted matches, as after a
/// join). One that passes in two or more parts joins none (`several_parts`). Until then the
/// image and its matches change nothing. Each hypothesis is a decision of the record; the links
/// it decides leave the open list. Returns the accepted links.
fn pose_unposed_ends(
    input: &mut SfmInput,
    params: &Params,
    parts: &mut [ReconRecord],
    spreads: &[f64],
    record: &mut LinkRecord,
) -> BTreeSet<(u32, u32)> {
    let part_of: BTreeMap<u32, usize> =
        parts.iter().enumerate().flat_map(|(k, p)| p.poses.iter().map(move |(i, _)| (*i, k))).collect();
    let mut ends: BTreeMap<(u32, usize), Vec<usize>> = BTreeMap::new();
    for (li, l) in input.links.iter().enumerate() {
        match (part_of.get(&l.a), part_of.get(&l.b)) {
            (Some(&p), None) => ends.entry((l.b, p)).or_default().push(li),
            (None, Some(&p)) => ends.entry((l.a, p)).or_default().push(li),
            _ => {}
        }
    }
    if ends.is_empty() {
        return BTreeSet::new();
    }
    // (image, part), its links (images a, b), its hypothesis.
    type Judgement = ((u32, usize), Vec<(u32, u32)>, Hypothesis);
    let mut judged: Vec<Judgement> = Vec::with_capacity(ends.len());
    {
        let ctx = Ctx::new(input, params);
        let states: Vec<Option<Recon>> = parts.iter().map(|r| r.recon(input)).collect();
        for (&(u, p), list) in &ends {
            let links: Vec<&LinkIn> = list.iter().map(|&li| &input.links[li]).collect();
            let seed = mix_seed(&[POSE_SEED, u64::from(u), parts[p].seed()]);
            let sigma0 = spreads.get(p).copied().unwrap_or(1.0);
            let h = hypothesis(&ctx, states[p].as_ref(), u, &links, sigma0, seed);
            judged.push(((u, p), links.iter().map(|l| (l.a, l.b)).collect(), h));
        }
    }
    // An image whose pose passes in two or more parts joins none.
    let mut passed: BTreeMap<u32, u32> = BTreeMap::new();
    for ((u, _), _, h) in &judged {
        if h.outcome == Outcome::Accepted {
            *passed.entry(*u).or_default() += 1;
        }
    }
    let mut accepted = BTreeSet::new();
    for ((u, p), links, mut h) in judged {
        if h.outcome == Outcome::Accepted && passed[&u] > 1 {
            h.outcome = Outcome::Unresolved;
            h.reason = Some("several_parts".into());
        }
        record.open.retain(|(a, b, _)| !links.contains(&(*a, *b)));
        record.decisions.push(Decision {
            parts: vec![p as u32],
            part_images: vec![parts[p].poses.len() as u32],
            links: links.clone(),
            shared: 0,
            matched: h.matched,
            dropped: h.dropped,
            fit_set: h.fit_set,
            check_set: h.check_set,
            outcome: h.outcome,
            reason: h.reason.clone(),
            fit: None,
            held_out: h.held_out,
            joint: None,
        });
        let (Outcome::Accepted, Some(pose)) = (h.outcome, h.pose) else { continue };
        accepted.extend(links);
        // The image leaves the part that held it unposed (the sets of images stay apart).
        for other in parts.iter_mut() {
            other.images.retain(|i| *i != u);
            other.not_oriented.retain(|(i, _)| *i != u);
        }
        join_image(input, &mut parts[p], u, pose, &h.joins);
    }
    accepted
}

/// Joins image `u` to `part` at `pose`: its observation of each (part's track, image's track)
/// moves to the part's track, whose point it then observes.
fn join_image(input: &mut SfmInput, part: &mut ReconRecord, u: u32, pose: Pose, joins: &[(u32, u32)]) {
    let index: BTreeMap<u32, usize> = input.tracks.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
    let point_at: BTreeMap<u32, usize> =
        part.points.iter().enumerate().filter(|(_, q)| q.component == 0).map(|(q, p)| (p.track, q)).collect();
    for &(tp, tu) in joins {
        let (Some(&kp), Some(&ku)) = (index.get(&tp), index.get(&tu)) else { continue };
        if kp != ku {
            let Some(at) = input.tracks[ku].obs.iter().position(|o| o.image == u) else { continue };
            if input.tracks[kp].obs.iter().any(|o| o.image == u) {
                continue;
            }
            let o = input.tracks[ku].obs.remove(at);
            input.tracks[kp].obs.push(o);
            input.tracks[kp].obs.sort_by_key(|o| o.image);
        }
        if let Some(&q) = point_at.get(&tp) {
            insert_sorted(&mut part.points[q].active, u);
        }
    }
    // A track left with one observation is none.
    input.tracks.retain(|t| t.obs.len() >= 2);
    insert_sorted(&mut part.images, u);
    part.poses.push((u, pose));
    part.poses.sort_by_key(|(i, _)| *i);
    if let Some(s) = input.images.iter().find(|i| i.id == u).map(|i| i.sensor)
        && !part.sensors.iter().any(|(x, _)| *x == s)
    {
        part.sensors.push((s, input.sensors[s].terms));
        part.sensors.sort_by_key(|(x, _)| *x);
    }
    part.not_oriented.retain(|(i, _)| *i != u);
}

/// The stationary candidates that stay (sparse §5.4 "Stationary tracks"): those whose
/// observations in the oriented images of one of the parts one scene point explains, also one
/// at a great distance, each within the outlier limit of the adjustment (k times the stated
/// accuracy times the part's spread, and the image-size cap). A candidate with fewer than two
/// observations in the oriented images of any part has nothing to explain it, and goes.
fn stationary_check(input: &SfmInput, params: &Params, parts: &[(ReconRecord, f64)]) -> BTreeSet<u32> {
    let check = SfmInput {
        sensors: input.sensors.clone(),
        images: input.images.clone(),
        tracks: input
            .tracks
            .iter()
            .filter(|t| t.stationary)
            .map(|t| TrackIn { selected: true, stationary: false, ..t.clone() })
            .collect(),
        pairs: vec![],
        links: vec![],
        waiting: vec![],
        loop_pairs: vec![],
        base: None,
    };
    let ctx = Ctx::new(&check, params);
    let states: Vec<(Recon, f64)> = parts.iter().filter_map(|(r, s)| Some((r.recon(&check)?, *s))).collect();
    let mut stays = BTreeSet::new();
    for (ti, t) in check.tracks.iter().enumerate() {
        let explained = states.iter().any(|(r, sigma0)| {
            let limit = |i: u32| {
                let cap = ctx.image_sensor.get(&i).map_or(f64::INFINITY, |&s| ctx.cap_px(s));
                (params.outlier_k * sigma0 * ctx.sigma(ti, i)).min(cap)
            };
            r.explains_track(&ctx, ti, &limit) == Some(true)
        });
        if explained {
            stays.insert(t.id);
        }
    }
    stays
}

/// The record of a set of parts (with its images) in the frame of its largest part, the points of
/// joined tracks under the kept id.
#[expect(clippy::too_many_arguments, reason = "the state of the joins, read once")]
fn join_parts(
    ctx: &Ctx<'_>,
    parts: &[ReconRecord],
    views: &[Option<PartView>],
    list: &[usize],
    images: BTreeSet<u32>,
    frame_of: &BTreeMap<usize, usize>,
    to_root: &BTreeMap<usize, Similarity>,
    rep_of: &dyn Fn(u32) -> u32,
) -> Option<(ReconRecord, Vec<u32>)> {
    let first_part = parts.get(*list.first()?)?;
    let posed: Vec<usize> = list.iter().copied().filter(|k| views[*k].is_some()).collect();
    let keep = list.first().and_then(|k| frame_of.get(k)).copied();
    let mut order: Vec<usize> = posed.clone();
    // The kept frame's part first: its reference is the gauge of the joined part.
    order.sort_by_key(|k| (Some(*k) != keep, *k));
    let moved: Vec<Recon> = order
        .iter()
        .filter_map(|k| {
            let v = views[*k].as_ref()?;
            let t = to_root.get(k).copied().unwrap_or(identity());
            let mut r = v.recon.clone();
            for pose in r.poses.values_mut() {
                *pose = move_pose(&t, pose);
            }
            for p in r.points.values_mut() {
                p.x = t.apply(&p.x);
            }
            Some(r)
        })
        .collect();
    let mut not_oriented: BTreeMap<u32, String> = BTreeMap::new();
    for &k in list {
        for (i, why) in parts[k].not_oriented.iter().filter(|(i, _)| images.contains(i)) {
            not_oriented.entry(*i).or_insert_with(|| why.clone());
        }
    }
    if moved.is_empty() {
        // No part of the set has a state: the record of its part, with the set's images.
        return Some((
            ReconRecord {
                images: images.into_iter().collect(),
                not_oriented: not_oriented.into_iter().collect(),
                ..first_part.clone()
            },
            vec![],
        ));
    }
    let merged = crate::end::merge(ctx, &moved);
    // The images of a part whose calibration copy is not the merged one: fitted to it after the
    // tracks are built again ([`refit_joined`]).
    let refit: Vec<u32> = moved
        .iter()
        .filter(|r| {
            r.cameras.iter().any(|(s, c)| merged.cameras.get(s).is_some_and(|g| g.terms() != c.terms()))
        })
        .flat_map(|r| r.poses.keys().copied())
        .collect();
    let mut points: BTreeMap<PointKey, Point> = BTreeMap::new();
    let principal = merged.principal_record();
    let focal = merged.focal_record();
    for ((track, _), p) in merged.points {
        let key = (rep_of(track), 0);
        match points.get_mut(&key) {
            Some(q) => {
                if p.active.len() > q.active.len() {
                    q.x = p.x;
                }
                q.active.extend(p.active.iter().copied());
                q.on |= p.on;
            }
            None => {
                points.insert(key, p);
            }
        }
    }
    let posed_images: BTreeSet<u32> = merged.poses.keys().copied().collect();
    not_oriented.retain(|i, _| !posed_images.contains(i));
    let first = order.first().map(|k| &parts[*k]);
    let record = ReconRecord {
        images: images.into_iter().collect(),
        sensors: merged.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(),
        poses: merged.poses.iter().map(|(i, p)| (*i, *p)).collect(),
        reference: merged.references.first().copied(),
        points: points
            .into_iter()
            .map(|((track, _), p)| PointRecord {
                track,
                component: 0,
                x: [p.x.x, p.x.y, p.x.z],
                active: p.active.into_iter().collect(),
                on: p.on,
            })
            .collect(),
        principal,
        focal,
        start: first.and_then(|r| r.start.clone()),
        not_oriented: not_oriented.into_iter().collect(),
        growth: None,
        earlier: vec![],
        base: list
            .iter()
            .flat_map(|k| parts[*k].base.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        base_links: list.iter().flat_map(|k| parts[*k].base_links.iter().cloned()).collect(),
    };
    Some((record, refit))
}

/// Fits the images of a joined record that came from a part with another calibration copy
/// (`refit`) to the record's copy, on the tracks built again: poses and the points they see,
/// the calibration and the other images held (the kept part is the gauge). The poses and points
/// of such a part fit its own copy, and judged by the merged one before any solve (the filter of
/// the first round of the end sequence) the observations that join it to the others go: three
/// parts of five images joined by a loop stood 3 to 6 px apart there, each part within 0.6 px
/// under its own copy, and the joined component separated (pxc-k43p). A fit that does not
/// converge changes nothing.
pub(crate) fn refit_joined(input: &SfmInput, params: &Params, record: &mut ReconRecord, refit: &[u32]) {
    let ctx = Ctx::new(input, params);
    let Some(mut recon) = record.recon(input) else { return };
    let free: BTreeSet<u32> = refit.iter().copied().filter(|i| recon.poses.contains_key(i)).collect();
    if free.is_empty() || free.len() == recon.poses.len() {
        return;
    }
    let mut built = crate::model::build(&ctx, &recon, Some(&free), &BTreeMap::new());
    if !parallaxcraft_ba::lm::solve(&mut built.problem, &params.solve)
        .is_ok_and(|r| r.stop == parallaxcraft_ba::StopReason::Converged)
    {
        return;
    }
    crate::model::write_back(&mut recon, &built);
    record.poses = recon.poses.iter().map(|(i, p)| (*i, *p)).collect();
    for p in &mut record.points {
        if let Some(q) = recon.points.get(&(p.track, p.component)) {
            p.x = [q.x.x, q.x.y, q.x.z];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_geometry::sample::Sampler;

    fn uniform(s: &mut Sampler, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (s.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(s: &mut Sampler) -> f64 {
        (0..12).map(|_| uniform(s, 0.0, 1.0)).sum::<f64>() - 6.0
    }

    /// Points of frame B seen from cameras near the origin, each with a tolerance of its own
    /// precision (one in two a point of many views: a hundred times more precise), and in
    /// frame A through `to_a`, moved by a smooth deformation of `angle` at the point's depth.
    fn scene(
        to_a: &dyn Fn(&Vector3<f64>) -> Vector3<f64>,
        angle: f64,
        seed: u64,
    ) -> (Vec<(Pair, Shared)>, BTreeMap<u32, f64>) {
        let mut s = Sampler::new(seed);
        let mut shared = Vec::new();
        let mut depth = BTreeMap::new();
        for k in 0..300u32 {
            let b = Vector3::new(
                uniform(&mut s, -5.0, 5.0),
                uniform(&mut s, -5.0, 5.0),
                uniform(&mut s, 4.0, 12.0),
            );
            let rho = b.norm();
            let sd = if k % 2 == 0 { 1e-5 } else { 1e-3 } * rho;
            let warp = Vector3::new((0.4 * b.x).sin(), (0.3 * b.y).cos(), (0.2 * b.z).sin()) * (angle * rho);
            let noise = Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * sd;
            let a = to_a(&(b + warp + noise));
            let covariance = Matrix3::identity() * (2.0 * sd * sd);
            shared
                .push(((k, k), Shared { key: u64::from(k), evidence: Evidence::Point { a, b, covariance } }));
            depth.insert(k, rho);
        }
        (shared, depth)
    }

    fn sets(shared: &[(Pair, Shared)]) -> (Vec<Shared>, Vec<Shared>) {
        let (mut fit, mut check) = (Vec::new(), Vec::new());
        for (k, (_, s)) in shared.iter().enumerate() {
            if k % 3 == 2 { check.push(*s) } else { fit.push(*s) }
        }
        (fit, check)
    }

    /// The deformation floor of a merge (pxc-lo62): two sub-models that differ by a smooth
    /// deformation of 1e-3 rad beyond their precision are one merge with the floor, and none
    /// without it (the precise points are off by many of their standard deviations); a false
    /// merge stays rejected with it: one whose fit set holds another transform (the floor is zero
    /// there, so its held-out set is judged on the precision alone), and one of points that match
    /// nothing (the floor reaches its largest value, which does not explain them).
    #[test]
    fn deformation_floor_merges_deformed_and_rejects_false() {
        let truth = Similarity {
            scale: 0.7,
            rotation: nalgebra::UnitQuaternion::from_euler_angles(0.2, -0.4, 1.1),
            translation: Vector3::new(1.0, 2.0, -3.0),
        };
        let inverse_truth = inverse(&truth);
        let to_a = |x: &Vector3<f64>| inverse_truth.apply(x);
        let params = SimilarityParams::default();
        let max = 8.0 * 2.8e-4;
        let decide = |shared: &[(Pair, Shared)], depth: &BTreeMap<u32, f64>| -> (f64, LinkDecision) {
            let (fit, _) = sets(shared);
            let SimilarityFit::Fitted { transform, .. } = similarity::fit(&fit, &params) else {
                return (f64::NAN, LinkDecision::Unresolved { reason: "no fit" });
            };
            let floor = deformation_floor(&transform, max, &|f| sets(&floored(shared, depth, f)).0);
            let (fit, check) = sets(&floored(shared, depth, floor));
            (floor, similarity::fit_and_check(&fit, &check, &params))
        };

        let (deformed, depth) = scene(&to_a, 1e-3, 3);
        let (fit, check) = sets(&deformed);
        assert!(matches!(similarity::fit_and_check(&fit, &check, &params), LinkDecision::Rejected { .. }));
        let (floor, decision) = decide(&deformed, &depth);
        assert!(floor > 1e-4 && floor < 2e-3, "floor {floor}");
        assert!(matches!(decision, LinkDecision::Accepted { .. }), "{decision:?}");

        // Precision alone explains an undeformed pair: no floor.
        let (exact, depth) = scene(&to_a, 0.0, 4);
        assert_eq!(decide(&exact, &depth).0, 0.0);

        // A repeated structure: the fit set holds another transform, the check set the true one.
        let other = Similarity { translation: truth.translation + Vector3::new(0.5, 0.0, 0.0), ..truth };
        let inverse_other = inverse(&other);
        let (false_fit, depth) = scene(&|x: &Vector3<f64>| inverse_other.apply(x), 0.0, 5);
        let (true_pairs, _) = scene(&to_a, 0.0, 5);
        let mixed: Vec<(Pair, Shared)> = false_fit
            .iter()
            .zip(&true_pairs)
            .enumerate()
            .map(|(k, (f, t))| if k % 3 == 2 { *t } else { *f })
            .collect();
        let (floor, decision) = decide(&mixed, &depth);
        assert_eq!(floor, 0.0);
        assert!(matches!(decision, LinkDecision::Rejected { .. }), "{decision:?}");

        // Points that match nothing: the floor at its largest explains too few.
        let mut s = Sampler::new(6);
        let junk: Vec<(Pair, Shared)> = deformed
            .iter()
            .map(|&(pair, sh)| match sh.evidence {
                Evidence::Point { b, covariance, .. } => {
                    let a = Vector3::new(
                        uniform(&mut s, -5.0, 5.0),
                        uniform(&mut s, -5.0, 5.0),
                        uniform(&mut s, 4.0, 12.0),
                    );
                    (pair, Shared { key: sh.key, evidence: Evidence::Point { a, b, covariance } })
                }
                _ => (pair, sh),
            })
            .collect();
        let (floor, decision) = decide(&junk, &depth);
        assert!(!matches!(decision, LinkDecision::Accepted { .. }), "floor {floor}: {decision:?}");
    }
}
