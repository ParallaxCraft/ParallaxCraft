//! The verification again after a calibration change (plans/fv/sparse.md §5.5 "Verification
//! again after a calibration change"; plans/fv/platform.md §5.16): the engine's part. After the
//! end sequence of a group, a sensor whose adjusted calibration moves a projected image position
//! past a stated amount from the start calibration that the match stage verified with
//! ([`changed_sensors`]) has its pairs verified again by the stage with the adjusted calibration;
//! the matches that this adds join the tracks here ([`join`]), and the end sequence runs again on
//! them (with the track extension, [`crate::adjust_after_end`]).
//!
//! **The change.** The largest move of the projected position over the image: each place of a
//! grid over the image is back-projected through the start calibration and projected through the
//! adjusted one; places that the start's valid region left out and the adjusted one covers count
//! as a change too. A change of the term values alone is not the measure. The stated amount is
//! the widest threshold of the verification (θ₀, [`AgainParams::limit_share`] of the mean image
//! side): a move below it changes no inlier at the kept threshold.
//!
//! **The joins.** A verified match that was no inlier before joins the tracks as the track rows
//! of sparse §5.4 join matches, within what the orientation holds: a match with one end in a
//! selected track whose images lack the other end's image extends that track (an added
//! observation, [`crate::ObsIn::added`]); a match with two ends in no track starts a new track
//! with the other such matches it meets (the union of their ends), selected under the tie-point
//! limit of the match stage (each of its images holds fewer selected tracks than the limit). A
//! location that two tracks claim, a track that gets two locations in one image, a match between
//! two tracks, or a new track with two locations in one image joins nothing: the joins are
//! one-to-one, and a merge of two tracks is the link decision's, not this step's. A track's id
//! is kept; a new track takes an id after every track of the matches product.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use nalgebra::{Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel};
use serde::{Deserialize, Serialize};

use crate::end::GroupResult;
use crate::input::{ObsIn, SfmInput, TrackIn};

/// The stated values of the step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgainParams {
    /// The step runs: the C3 step setting `verify_again`.
    pub on: bool,
    /// The stated amount of a change: the largest move of a projected image position, as a
    /// share of the mean of the image's width and height (the verification's widest threshold
    /// θ₀, `parallaxcraft_match::verify::Settings::widest`).
    pub limit_share: f64,
    /// The grid of places measured: this many on each side of the image.
    pub grid: u32,
}

impl Default for AgainParams {
    fn default() -> Self {
        // Off: measured without a gain on gopro-415 and the M1 lens scenes (pxc-8ck2).
        Self { on: false, limit_share: 0.004, grid: 33 }
    }
}

/// The change of one sensor's calibration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorChange {
    pub sensor: usize,
    /// The largest move of a projected position over the places that both calibrations cover,
    /// pixels.
    pub moved_px: f64,
    /// Places of the grid that the adjusted calibration covers and the start did not.
    pub gained: u32,
    /// Places of the grid whose start ray has no projection in the image under the adjusted
    /// calibration.
    pub lost: u32,
    /// Past the stated amount: its pairs are verified again.
    pub changed: bool,
}

/// The start camera of a sensor of the input; `None` when its calibration fails the checks.
pub fn start_camera(input: &SfmInput, sensor: usize) -> Option<Camera> {
    let s = input.sensors.get(sensor)?;
    Camera::new(s.model, s.width, s.height, s.terms).ok()
}

/// The adjusted camera of a sensor of a group result, with an image's own principal-point and
/// focal-length offsets (`principal`, `focal`).
pub fn adjusted_camera(
    input: &SfmInput,
    result: &GroupResult,
    sensor: usize,
    (principal, focal): ([f64; 2], f64),
) -> Option<Camera> {
    let s = input.sensors.get(sensor)?;
    let r = result.sensors.iter().find(|r| r.sensor == sensor)?;
    let mut terms = r.terms;
    terms.cx += principal[0];
    terms.cy += principal[1];
    terms.f += focal;
    Camera::new(s.model, s.width, s.height, terms).ok()
}

/// The change of each sensor that the group published, from its start in `input`.
pub fn changed_sensors(input: &SfmInput, result: &GroupResult, p: &AgainParams) -> Vec<SensorChange> {
    let mut out = Vec::new();
    for r in &result.sensors {
        let (Some(start), Some(adjusted)) =
            (start_camera(input, r.sensor), adjusted_camera(input, result, r.sensor, ([0.0, 0.0], 0.0)))
        else {
            continue;
        };
        let s = &input.sensors[r.sensor];
        let (moved_px, gained, lost) = change(&start, &adjusted, s.width, s.height, p.grid.max(2));
        let limit = p.limit_share * 0.5 * (f64::from(s.width) + f64::from(s.height));
        out.push(SensorChange {
            sensor: r.sensor,
            moved_px,
            gained,
            lost,
            changed: moved_px > limit || gained > 0 || lost > 0,
        });
    }
    out
}

/// The largest move of a projected position over a grid of `n` × `n` places of the image (the
/// centres of its outer pixels and evenly between), the places that `after` covers and `before`
/// did not, and those whose `before` ray `after` does not project into the image. The move is
/// always finite: a place without a projection is lost, not moved (a non-finite number does not
/// survive the task's stored state).
fn change(before: &Camera, after: &Camera, width: u32, height: u32, n: u32) -> (f64, u32, u32) {
    let (mut moved, mut gained, mut lost) = (0.0f64, 0u32, 0u32);
    let place = |k: u32, side: u32| f64::from(side.saturating_sub(1)) * f64::from(k) / f64::from(n - 1);
    for v in 0..n {
        for u in 0..n {
            let pixel = Vector2::new(place(u, width), place(v, height));
            match before.back_project(&pixel) {
                Ok(ray) => {
                    let d: Vector3<f64> = ray.direction.into_inner();
                    match after.project(&d).valid_pixel().map(|q| (q - pixel).norm()) {
                        Some(m) if m.is_finite() => moved = moved.max(m),
                        _ => lost += 1,
                    }
                }
                Err(_) => {
                    if after.back_project(&pixel).is_ok() {
                        gained += 1;
                    }
                }
            }
        }
    }
    (moved, gained, lost)
}

/// One end of a match: its image (local id), location id, stored-grid pixel, feature scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct End {
    pub image: u32,
    pub location: u32,
    pub pixel: [f64; 2],
    pub scale: f64,
}

impl End {
    fn key(&self) -> (u32, u32) {
        (self.image, self.location)
    }

    fn obs(&self) -> ObsIn {
        ObsIn {
            image: self.image,
            pixel: self.pixel,
            scale: self.scale,
            location: self.location,
            added: true,
        }
    }
}

/// A match that the verification again added: no inlier of the pair before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewMatch {
    pub a: End,
    pub b: End,
}

/// What the joins did with the new matches.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinRecord {
    /// New matches whose two ends are in one track already.
    pub in_track: u64,
    /// Observations added to tracks, and the tracks they extend.
    pub extended: u64,
    pub tracks_extended: u64,
    /// New tracks, and their observations.
    pub new_tracks: u64,
    pub new_observations: u64,
    /// New tracks left out by the tie-point limit.
    pub over_limit: u64,
    /// New matches that join nothing: two tracks met, a location claimed twice, a track with two
    /// locations in one image, a track not in the selection.
    pub conflicts: u64,
}

/// Joins the new matches to the tracks of `input` ([module text](self)). `limit` is the
/// tie-point limit of the match stage (0: none), `next_id` the first id of a new track. Returns
/// the input with the joins (`None` when nothing joined) and the record.
pub fn join(
    input: &SfmInput,
    matches: &[NewMatch],
    limit: u32,
    next_id: u32,
) -> (Option<SfmInput>, JoinRecord) {
    let mut record = JoinRecord::default();
    // The track of each (image, location) of the input, and the images of each track.
    let mut at: HashMap<(u32, u32), usize> = HashMap::new();
    for (ti, t) in input.tracks.iter().enumerate() {
        for o in &t.obs {
            at.insert((o.image, o.location), ti);
        }
    }
    let images_of = |ti: usize| -> BTreeSet<u32> { input.tracks[ti].obs.iter().map(|o| o.image).collect() };

    // The claims of an end by a track, and the matches with both ends free.
    let mut claims: BTreeMap<(u32, u32), Vec<(usize, End)>> = BTreeMap::new();
    let mut free: Vec<NewMatch> = Vec::new();
    for m in matches {
        match (at.get(&m.a.key()).copied(), at.get(&m.b.key()).copied()) {
            (Some(x), Some(y)) if x == y => record.in_track += 1,
            (Some(_), Some(_)) => record.conflicts += 1,
            (Some(t), None) | (None, Some(t)) => {
                let end = if at.contains_key(&m.a.key()) { m.b } else { m.a };
                if input.tracks[t].selected && !images_of(t).contains(&end.image) {
                    claims.entry(end.key()).or_default().push((t, end));
                } else {
                    record.conflicts += 1;
                }
            }
            (None, None) => free.push(*m),
        }
    }
    // One track for each claimed location, one location for each (track, image).
    let mut by_track_image: BTreeMap<(usize, u32), BTreeSet<u32>> = BTreeMap::new();
    let mut single: Vec<(usize, End)> = Vec::new();
    for list in claims.values() {
        let tracks: BTreeSet<usize> = list.iter().map(|(t, _)| *t).collect();
        if tracks.len() > 1 {
            record.conflicts += list.len() as u64;
            continue;
        }
        let (t, end) = list[0];
        record.conflicts += list.len() as u64 - 1;
        by_track_image.entry((t, end.image)).or_default().insert(end.location);
        single.push((t, end));
    }
    let mut added: BTreeMap<usize, Vec<ObsIn>> = BTreeMap::new();
    let mut claimed: BTreeSet<(u32, u32)> = BTreeSet::new();
    for (t, end) in single {
        if by_track_image[&(t, end.image)].len() > 1 {
            record.conflicts += 1;
            continue;
        }
        claimed.insert(end.key());
        added.entry(t).or_default().push(end.obs());
    }
    record.extended = added.values().map(|v| v.len() as u64).sum();
    record.tracks_extended = added.len() as u64;

    // New tracks: the union of the free ends of the free matches.
    let mut ends: BTreeMap<(u32, u32), End> = BTreeMap::new();
    let mut edges = Vec::new();
    for m in &free {
        if claimed.contains(&m.a.key()) || claimed.contains(&m.b.key()) {
            record.conflicts += 1;
            continue;
        }
        ends.entry(m.a.key()).or_insert(m.a);
        ends.entry(m.b.key()).or_insert(m.b);
        edges.push((m.a.key(), m.b.key()));
    }
    let keys: Vec<(u32, u32)> = ends.keys().copied().collect();
    let index: BTreeMap<(u32, u32), usize> = keys.iter().enumerate().map(|(k, e)| (*e, k)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    fn root(parent: &mut [usize], mut k: usize) -> usize {
        while parent[k] != k {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }
        k
    }
    let mut edges_of: BTreeMap<usize, u64> = BTreeMap::new();
    for (a, b) in &edges {
        let (ra, rb) = (root(&mut parent, index[a]), root(&mut parent, index[b]));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    for (a, _) in &edges {
        let r = root(&mut parent, index[a]);
        *edges_of.entry(r).or_default() += 1;
    }
    let mut groups: BTreeMap<usize, Vec<End>> = BTreeMap::new();
    for (k, key) in keys.iter().enumerate() {
        let r = root(&mut parent, k);
        groups.entry(r).or_default().push(ends[key]);
    }
    // The selected tracks of each image, for the tie-point limit.
    let mut count: HashMap<u32, u32> = HashMap::new();
    for t in input.tracks.iter().filter(|t| t.selected) {
        for o in &t.obs {
            *count.entry(o.image).or_default() += 1;
        }
    }
    for o in added.values().flatten() {
        *count.entry(o.image).or_default() += 1;
    }
    let mut out_tracks: Vec<TrackIn> = Vec::new();
    for (r, mut group) in groups {
        let images: BTreeSet<u32> = group.iter().map(|e| e.image).collect();
        if images.len() != group.len() {
            record.conflicts += edges_of.get(&r).copied().unwrap_or(0);
            continue;
        }
        if limit > 0 && images.iter().any(|i| count.get(i).copied().unwrap_or(0) >= limit) {
            record.over_limit += 1;
            continue;
        }
        for i in &images {
            *count.entry(*i).or_default() += 1;
        }
        group.sort_by_key(|e| e.image);
        record.new_observations += group.len() as u64;
        out_tracks.push(TrackIn {
            id: next_id + out_tracks.len() as u32,
            selected: true,
            obs: group.iter().map(End::obs).collect(),
            stationary: false,
        });
    }
    record.new_tracks = out_tracks.len() as u64;
    if added.is_empty() && out_tracks.is_empty() {
        return (None, record);
    }
    let mut out = crate::extend::add_observations(input, &added);
    out.tracks.extend(out_tracks);
    (Some(out), record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(image: u32, location: u32) -> End {
        End { image, location, pixel: [f64::from(location), 0.0], scale: 1.0 }
    }

    fn track(id: u32, obs: &[(u32, u32)]) -> TrackIn {
        TrackIn {
            id,
            selected: true,
            obs: obs.iter().map(|&(i, l)| ObsIn { image: i, location: l, ..ObsIn::default() }).collect(),
            stationary: false,
        }
    }

    /// The joins are one-to-one (sparse §5.4 track rows): a location that two tracks claim joins
    /// neither, a track that would get two locations in one image gets none, a free match with
    /// two locations of one image starts no track, and the tie-point limit holds new tracks.
    #[test]
    fn new_matches_join_one_to_one_and_under_the_limit() {
        let input = SfmInput {
            tracks: vec![
                track(0, &[(0, 1), (1, 1)]),
                track(1, &[(0, 2), (1, 2)]),
                track(2, &[(0, 3), (1, 3)]),
            ],
            ..SfmInput::default()
        };
        let m = |a: End, b: End| NewMatch { a, b };
        let matches = [
            // Extends track 0 into image 2.
            m(end(0, 1), end(2, 10)),
            // Location (2, 20) claimed by tracks 1 and 2: neither.
            m(end(0, 2), end(2, 20)),
            m(end(1, 3), end(2, 20)),
            // Track 2 would get two locations in image 3: none.
            m(end(0, 3), end(3, 30)),
            m(end(1, 3), end(3, 31)),
            // Two tracks met: nothing.
            m(end(0, 1), end(1, 2)),
            // A new track over images 2, 3, 4.
            m(end(2, 40), end(3, 40)),
            m(end(3, 40), end(4, 40)),
            // A free group with two locations in image 4: no track.
            m(end(2, 50), end(4, 50)),
            m(end(2, 50), end(4, 51)),
        ];
        let (out, r) = join(&input, &matches, 0, 100);
        let out = out.unwrap();
        let obs = |t: &TrackIn| t.obs.iter().map(|o| (o.image, o.location, o.added)).collect::<Vec<_>>();
        assert_eq!(obs(&out.tracks[0]), [(0, 1, false), (1, 1, false), (2, 10, true)]);
        assert_eq!(out.tracks[1].obs.len(), 2);
        assert_eq!(out.tracks[2].obs.len(), 2);
        assert_eq!(out.tracks.len(), 4);
        assert_eq!(
            (out.tracks[3].id, obs(&out.tracks[3])),
            (100, vec![(2, 40, true), (3, 40, true), (4, 40, true)])
        );
        assert_eq!((r.extended, r.new_tracks, r.new_observations), (1, 1, 3));
        assert_eq!(r.conflicts, 2 + 2 + 1 + 2);
        // Images 2 and 3 hold one selected track each after the extension: a limit of 1 keeps
        // the new track out.
        let (_, r) = join(&input, &matches, 1, 100);
        assert_eq!((r.new_tracks, r.over_limit), (0, 1));
    }
}
