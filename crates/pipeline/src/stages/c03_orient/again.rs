//! The verification again after a calibration change (plans/fv/sparse.md §5.5 "Verification
//! again after a calibration change"; plans/fv/platform.md §5.16): the stage's part. In the last
//! segment of an adjustment chain, after the end sequence, the ordinary accepted links (no
//! critical or provisional link: the view graph does not change) of a sensor whose calibration
//! changed past the stated amount ([`parallaxcraft_sfm::again::changed_sensors`]) are verified
//! again with the adjusted calibration, once per sensor and adjustment, with no new match task:
//! the stored candidates of the match stage and its guided inliers, by the verification of
//! [`parallaxcraft_match::verify`] with the switches that the match stage verified with. The
//! calibration is a declared input of verification (platform §5.16).
//!
//! **The start of the verification.** Both images of such a link are cameras of one published
//! component, so their relative pose is known: the verification starts from its essential matrix
//! ([`parallaxcraft_match::verify::Models::of_pose`], [`parallaxcraft_match::verify::verify_from`])
//! and draws no samples. The support kind stays general; a link the verification no longer holds
//! gives no support (nothing is added from it), and its earlier observations stay to the outlier
//! tests of the end sequence.
//!
//! **What joins.** The inliers that were none before, less those with an end on an excluded
//! pixel of the mask for tie points, join the tracks ([`parallaxcraft_sfm::again::join`]); then
//! the track extension and the end sequence run again on the result (the adjustment task).
//!
//! Not run under a kept base (its calibrations are the base's) nor with fewer tie points (the
//! tracks the lower limit leaves out are triangulated after the end sequence from the plan's
//! tracks).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use parallaxcraft_artifact::matches::{
    CandidateMatch, Candidates, FeatureSet, KeyPoint, Verified, VerifyOutcome,
};
use parallaxcraft_match::verify;
use parallaxcraft_sfm::again::{self as engine, End, JoinRecord, NewMatch, SensorChange};
use parallaxcraft_sfm::end::GroupResult;
use parallaxcraft_sfm::{Params, SfmInput};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_types::{ContentHash, Pose};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{OrientPlan, wrong_input};
use crate::task::TaskFailure;

/// What the plan holds for the step: from the matches product.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgainPlan {
    /// The tie-point limit of the match stage's selection (0: none).
    pub tie_limit: u32,
    /// The tracks of the matches product: a new track takes an id from here on.
    pub track_ids: u32,
    /// With the mask for tie points: the valid pixels of each masked image (local index).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tie_masks: Vec<(u32, ContentHash)>,
}

/// An ordinary accepted link of the matches: its images (local indices, as the stored pair has
/// them: a is the smaller image id), its candidates and its verified pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgainPair {
    pub a: u32,
    pub b: u32,
    pub candidates: ContentHash,
    pub verified: ContentHash,
}

/// The length of a stored [`AgainPair`]: a, b `u32`, candidates and verified 32 bytes each.
pub const PAIR_LEN: usize = 72;

/// The pairs in the form of the plan's chunk.
pub fn encode_pairs(pairs: &[AgainPair]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pairs.len() * PAIR_LEN);
    for p in pairs {
        out.extend_from_slice(&p.a.to_le_bytes());
        out.extend_from_slice(&p.b.to_le_bytes());
        out.extend_from_slice(p.candidates.as_bytes());
        out.extend_from_slice(p.verified.as_bytes());
    }
    out
}

/// The pairs of the plan's chunk.
pub fn decode_pairs(bytes: &[u8]) -> Vec<AgainPair> {
    let hash = |r: &[u8]| ContentHash::from_bytes(r.try_into().unwrap_or([0; 32]));
    bytes
        .as_chunks::<PAIR_LEN>()
        .0
        .iter()
        .map(|r| AgainPair {
            a: u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
            b: u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
            candidates: hash(&r[8..40]),
            verified: hash(&r[40..72]),
        })
        .collect()
}

/// What the step did in one group.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgainRecord {
    pub sensors: Vec<SensorChange>,
    pub pairs: u64,
    pub verified: u64,
    pub inliers_before: u64,
    pub inliers_after: u64,
    pub new_matches: u64,
    pub masked: u64,
    pub join: JoinRecord,
    /// The end sequence ran again on the joins, and its result was kept.
    pub adjusted: bool,
    pub kept: bool,
}

impl AgainRecord {
    /// Adds the counts of another group's record (the sensors are each group's own).
    pub fn add(&mut self, o: &Self) {
        self.sensors.extend(o.sensors.iter().copied());
        self.pairs += o.pairs;
        self.verified += o.verified;
        self.inliers_before += o.inliers_before;
        self.inliers_after += o.inliers_after;
        self.new_matches += o.new_matches;
        self.masked += o.masked;
        let (j, k) = (&mut self.join, &o.join);
        j.in_track += k.in_track;
        j.extended += k.extended;
        j.tracks_extended += k.tracks_extended;
        j.new_tracks += k.new_tracks;
        j.new_observations += k.new_observations;
        j.over_limit += k.over_limit;
        j.conflicts += k.conflicts;
    }
}

/// The result of verifying one link again: before and after inlier counts, verified, the new
/// matches (both ends with their key points), and those left out by the mask.
struct PairResult {
    before: u64,
    after: u64,
    verified: bool,
    new: Vec<NewMatch>,
    masked: u64,
}

/// The relative pose of two cameras (`x_b = R x_a + t`).
fn relative(a: &Pose, b: &Pose) -> Pose {
    let rotation = b.rotation * a.rotation.inverse();
    Pose { rotation, translation: b.translation - rotation * a.translation }
}

fn key_end(image: u32, location: u32, k: &KeyPoint) -> End {
    End { image, location, pixel: [f64::from(k.x), f64::from(k.y)], scale: f64::from(k.sigma) }
}

/// A camera's own principal-point and focal-length offsets.
type OwnTerms = ([f64; 2], f64);

/// Runs the step on the published result of a group: `input` is the input of its end sequence.
/// Returns the input with the joins (`None` when nothing joined, or no sensor changed) and the
/// record. `cancel` is checked between the reads.
pub fn verify_again(
    store: &dyn ArtifactStore,
    plan: &OrientPlan,
    input: &SfmInput,
    params: &Params,
    result: &GroupResult,
    cancel: &(dyn Fn() -> Result<(), TaskFailure> + Sync),
) -> Result<(Option<SfmInput>, AgainRecord), TaskFailure> {
    let mut record =
        AgainRecord { sensors: engine::changed_sensors(input, result, &params.again), ..Default::default() };
    let changed: BTreeSet<usize> = record.sensors.iter().filter(|s| s.changed).map(|s| s.sensor).collect();
    let Some(again) = plan.again.as_ref() else { return Ok((None, record)) };
    if changed.is_empty() {
        return Ok((None, record));
    }
    // Each camera of the published components: its component, pose and own principal and
    // focal-length offsets.
    let mut camera: HashMap<u32, (usize, Pose, OwnTerms)> = HashMap::new();
    for (c, comp) in result.components.iter().enumerate() {
        for p in &comp.images {
            camera.insert(p.image, (c, p.pose, (p.principal, p.focal)));
        }
    }
    let sensor_of = |i: u32| input.images.get(i as usize).map(|x| x.sensor);
    let pairs: Vec<&AgainPair> = plan
        .again_pairs
        .iter()
        .filter(|p| match (camera.get(&p.a), camera.get(&p.b)) {
            (Some(a), Some(b)) if a.0 == b.0 => {
                [p.a, p.b].iter().any(|&i| sensor_of(i).is_some_and(|s| changed.contains(&s)))
            }
            _ => false,
        })
        .collect();
    record.pairs = pairs.len() as u64;
    if pairs.is_empty() {
        return Ok((None, record));
    }
    // The key points of the images of these pairs, and the masks for tie points, read once.
    let images: BTreeSet<u32> = pairs.iter().flat_map(|p| [p.a, p.b]).collect();
    let points: BTreeMap<u32, Vec<KeyPoint>> = images
        .par_iter()
        .filter_map(|&i| plan.images.get(i as usize).and_then(|x| x.features).map(|f| (i, f)))
        .map(|(i, f)| -> Result<(u32, Vec<KeyPoint>), TaskFailure> {
            cancel()?;
            let bytes = store.get(&f, &READ_BUDGET)?;
            let set = FeatureSet::decode_points(&bytes, &f, &READ_BUDGET)
                .map_err(|e| wrong_input(format!("{f}: {e}")))?;
            Ok((i, set.keypoints))
        })
        .collect::<Result<_, _>>()?;
    let mut masks: BTreeMap<u32, parallaxcraft_image::mask::ValidMask> = BTreeMap::new();
    for (i, m) in again.tie_masks.iter().filter(|(i, _)| images.contains(i)) {
        let mask = parallaxcraft_image::mask::ValidMask::decode(&store.get(m, &READ_BUDGET)?)
            .map_err(|e| wrong_input(format!("the valid pixels {m}: {e}")))?;
        masks.insert(*i, mask);
    }
    let excluded = |image: u32, k: &KeyPoint| -> bool {
        let Some(m) = masks.get(&image) else { return false };
        let (x, y) = (f64::from(k.x).floor(), f64::from(k.y).floor());
        x < 0.0
            || y < 0.0
            || x >= f64::from(m.width())
            || y >= f64::from(m.height())
            || !m.get(x as u32, y as u32)
    };
    let results: Vec<PairResult> = pairs
        .par_iter()
        .map(|p| -> Result<PairResult, TaskFailure> {
            cancel()?;
            let none = PairResult { before: 0, after: 0, verified: false, new: vec![], masked: 0 };
            let (Some(kp_a), Some(kp_b)) = (points.get(&p.a), points.get(&p.b)) else { return Ok(none) };
            let earlier = Verified::decode(&store.get(&p.verified, &READ_BUDGET)?, &p.verified, &READ_BUDGET)
                .map_err(|e| wrong_input(format!("{}: {e}", p.verified)))?;
            // A pair verified on another search than its candidates' (a trial policy) is not
            // verified again: its candidates are not what it was verified on.
            if earlier.header.fallback.is_some()
                || !matches!(earlier.header.outcome, VerifyOutcome::Verified { .. })
            {
                return Ok(none);
            }
            let candidates =
                Candidates::decode(&store.get(&p.candidates, &READ_BUDGET)?, &p.candidates, &READ_BUDGET)
                    .map_err(|e| wrong_input(format!("{}: {e}", p.candidates)))?;
            let (ia, ib) = (&input.images[p.a as usize], &input.images[p.b as usize]);
            let (sa, sb) = (&input.sensors[ia.sensor], &input.sensors[ib.sensor]);
            let mut list = if earlier.header.pair_filter {
                let side = |s: &parallaxcraft_sfm::SensorIn| f64::from(s.width.max(s.height));
                parallaxcraft_match::neighbours::filter_matches(
                    &candidates.matches,
                    kp_a,
                    kp_b,
                    (side(sa), side(sb)),
                )
            } else {
                candidates.matches
            };
            // The guided inliers are verified again too (they keep their guided state: they are
            // inliers of the pair before, so they add nothing new here).
            let (used_a, used_b): (BTreeSet<u32>, BTreeSet<u32>) =
                list.iter().map(|m| (m.location_a, m.location_b)).unzip();
            list.extend(
                earlier
                    .inliers
                    .iter()
                    .zip(earlier.guided.iter().chain(std::iter::repeat(&false)))
                    .filter_map(|(m, g)| {
                        (*g && !used_a.contains(&m.location_a) && !used_b.contains(&m.location_b))
                            .then_some(*m)
                    }),
            );
            let (ca, cb) = (&camera[&p.a], &camera[&p.b]);
            let (Some(cam_a), Some(cam_b)) = (
                engine::adjusted_camera(input, result, ia.sensor, ca.2),
                engine::adjusted_camera(input, result, ib.sensor, cb.2),
            ) else {
                return Ok(none);
            };
            let Some(prior) = verify::Models::of_pose(&relative(&ca.1, &cb.1)) else { return Ok(none) };
            let settings = verify::Settings {
                cut: !earlier.header.no_geometric_cut,
                neighbours: earlier.header.pair_filter,
                ..verify::Settings::default()
            };
            let view = |camera, points, s: &parallaxcraft_sfm::SensorIn| verify::View {
                camera: Some(camera),
                points,
                width: s.width,
                height: s.height,
            };
            let mut seed = [0u8; 8];
            seed.copy_from_slice(&p.verified.as_bytes()[..8]);
            let seed = u64::from_le_bytes(seed) ^ super::SEED;
            let (v, _) = verify::verify_from(
                &list,
                &view(&cam_a, kp_a, sa),
                &view(&cam_b, kp_b, sb),
                seed,
                &settings,
                &prior,
            );
            let before = earlier.inliers.len() as u64;
            if !matches!(v.outcome, VerifyOutcome::Verified { .. }) {
                return Ok(PairResult { before, ..none });
            }
            let old: BTreeSet<(u32, u32)> =
                earlier.inliers.iter().map(|m| (m.location_a, m.location_b)).collect();
            let mut out =
                PairResult { before, after: v.inliers.len() as u64, verified: true, new: vec![], masked: 0 };
            for m in v.inliers.iter().filter(|m| !old.contains(&(m.location_a, m.location_b))) {
                let CandidateMatch { feature_a, feature_b, location_a, location_b, .. } = *m;
                let (Some(ka), Some(kb)) = (kp_a.get(feature_a as usize), kp_b.get(feature_b as usize))
                else {
                    continue;
                };
                if excluded(p.a, ka) || excluded(p.b, kb) {
                    out.masked += 1;
                    continue;
                }
                out.new.push(NewMatch { a: key_end(p.a, location_a, ka), b: key_end(p.b, location_b, kb) });
            }
            Ok(out)
        })
        .collect::<Result<_, _>>()?;
    drop(points);
    let mut new = Vec::new();
    for r in results {
        record.verified += u64::from(r.verified);
        record.inliers_before += r.before;
        record.inliers_after += r.after;
        record.masked += r.masked;
        record.new_matches += r.new.len() as u64 + r.masked;
        new.extend(r.new);
    }
    let (joined, join) = engine::join(input, &new, again.tie_limit, again.track_ids);
    record.join = join;
    Ok((joined, record))
}
