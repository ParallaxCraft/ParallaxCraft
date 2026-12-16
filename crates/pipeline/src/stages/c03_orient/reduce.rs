//! Fewer tie points for a large final adjustment (plans/fv/sparse.md §5.6 row "Fewer tie points
//! for the large problem"; pxc-qadf, pxc-1ifc, pxc-4zbf). When the adjustment of a group does not
//! fit the node's memory with the tie points of the match stage's selection (by either method of
//! the reduced system), its adjustment uses a lower tie-point limit, and the tracks it leaves out
//! are triangulated afterwards with the cameras and the calibration held. Whole tracks and a
//! minimum per image, as the match stage's rule (`parallaxcraft_match::select`), for the
//! adjustment only; it is not a setting.
//!
//! The rule, over the selected tracks with two or more observations in the group's images (the
//! points the adjustment can have), counted on those observations only:
//!
//! 1. Kept always: the tracks on partition borders (observations in the own images of two or
//!    more sub-models: they tie the merged sub-models together) and the tracks across sensors
//!    (observations in images of two or more sensors: they tie the calibrations to each other).
//!    The input has no marker tracks yet; they will be kept the same way.
//! 2. The others in a fixed pseudo-random order of their ids ([`order_key`]), so that the kept
//!    set is a sample of the whole set rather than its longest tracks: the match stage's order
//!    (more observations first) keeps the long tracks, which lie near the image centres, and a
//!    calibration fitted on them bends the block (pxc-4zbf on gopro-415 at the floor: cameras
//!    0.149 deg from the reference's against the whole set's 0.083; in this order 0.086).
//! 3. The cells first: a track is kept when one of its observations lies in a cell of the
//!    4 × 4 grid of its image ([`parallaxcraft_sfm::model::cell_bit`], the pose rule's grid)
//!    that has fewer than ⌈limit / 16⌉ kept tracks when it is reached.
//! 4. Then the images: a track is kept when one of its images has fewer than the limit of kept
//!    tracks when it is reached.
//!
//! So every image keeps at least min(limit, its tracks), and each cell of it at least
//! min(⌈limit / 16⌉, its tracks). The plan states for each group a ladder of limits
//! ([`ladder`]): from [`FLOOR`], the plan's minimum per image, up by a factor of √2 while below
//! the most tracks of an image, with the points and observations each keeps; the stage planning
//! takes the highest that fits the node ([`super::adjustment_for`]).

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_sfm::SfmInput;
use parallaxcraft_sfm::model::cell_bit;
use serde::{Deserialize, Serialize};

/// The fewest tie points per image that a reduction keeps (plans/fv/sparse.md §5.6: the stated
/// minimum per image, 1,000): a group that does not fit with it is refused at planning.
pub const FLOOR: u32 = 1000;

/// The cells of the grid of an image (4 × 4, [`cell_bit`]).
const CELLS: u32 = 16;

/// The place of a track in the order of the rule: a fixed mix of its id (the finaliser of
/// MurmurHash3), so that the order is a pseudo-random sample of the tracks that the same
/// input always gives again.
fn order_key(id: u32) -> u32 {
    let mut x = id;
    x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

/// One limit of a group's ladder, with what the adjustment keeps at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rung {
    pub limit: u32,
    pub points: u64,
    pub observations: u64,
}

/// The tracks of one group in the order of the rule.
#[derive(Debug)]
pub struct GroupTracks {
    /// Track indices of the input, in the order of the rule: the kept-always tracks first.
    order: Vec<usize>,
    /// The slots of the group's images of each track, by its place in `order`.
    slots: Vec<Vec<u32>>,
    /// The cell of the grid of its image ([`cell_bit`]) of each observation of `slots`.
    cells: Vec<Vec<u8>>,
    /// How many of `order` are kept always.
    forced: usize,
    /// The images of the group.
    images: usize,
}

impl GroupTracks {
    /// The tracks of the group of `images`; `submodel_of` gives the sub-model that holds each
    /// image as its own (empty: no partition).
    pub fn new(input: &SfmInput, images: &BTreeSet<u32>, submodel_of: &BTreeMap<u32, u32>) -> Self {
        let slot: BTreeMap<u32, u32> = images.iter().enumerate().map(|(k, &i)| (i, k as u32)).collect();
        let sensor: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
        let size = |i: u32| {
            sensor.get(&i).and_then(|&s| input.sensors.get(s)).map_or((1, 1), |s| (s.width, s.height))
        };
        // (forced, order key, index) for the order, and the slots and cells.
        let mut rows: Vec<(bool, u32, usize)> = Vec::new();
        let mut slots_of: BTreeMap<usize, (Vec<u32>, Vec<u8>)> = BTreeMap::new();
        for (ti, t) in input.tracks.iter().enumerate() {
            if !t.selected || t.stationary {
                continue;
            }
            let obs: Vec<_> = t.obs.iter().filter(|o| slot.contains_key(&o.image)).collect();
            if obs.len() < 2 {
                continue;
            }
            let sensors: BTreeSet<usize> = obs.iter().filter_map(|o| sensor.get(&o.image).copied()).collect();
            let parts: BTreeSet<u32> =
                obs.iter().filter_map(|o| submodel_of.get(&o.image).copied()).collect();
            let cells = obs
                .iter()
                .map(|o| {
                    let (w, h) = size(o.image);
                    cell_bit(&nalgebra::Vector2::new(o.pixel[0], o.pixel[1]), w, h).trailing_zeros() as u8
                })
                .collect();
            rows.push((sensors.len() > 1 || parts.len() > 1, order_key(t.id), ti));
            slots_of.insert(ti, (obs.iter().map(|o| slot[&o.image]).collect(), cells));
        }
        rows.sort_by(|p, q| q.0.cmp(&p.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
        let forced = rows.iter().take_while(|r| r.0).count();
        let order: Vec<usize> = rows.iter().map(|r| r.2).collect();
        let (slots, cells) = order.iter().map(|ti| slots_of.remove(ti).unwrap_or_default()).unzip();
        Self { order, slots, cells, forced, images: images.len() }
    }

    /// Whether each track of the order is kept at `limit`: the kept-always tracks, then the
    /// cells' pass, then the images' pass.
    fn kept(&self, limit: u32) -> Vec<bool> {
        let per_cell = limit.div_ceil(CELLS);
        let cell = |s: u32, c: u8| s as usize * CELLS as usize + c as usize;
        let mut counts = vec![0u32; self.images];
        let mut cell_counts = vec![0u32; self.images * CELLS as usize];
        let mut kept = vec![false; self.order.len()];
        for k in 0..self.order.len() {
            let obs = || self.slots[k].iter().zip(&self.cells[k]);
            if k >= self.forced && !obs().any(|(&s, &c)| cell_counts[cell(s, c)] < per_cell) {
                continue;
            }
            kept[k] = true;
            for (&s, &c) in obs() {
                counts[s as usize] += 1;
                cell_counts[cell(s, c)] += 1;
            }
        }
        for k in self.forced..self.order.len() {
            if kept[k] || !self.slots[k].iter().any(|&s| counts[s as usize] < limit) {
                continue;
            }
            kept[k] = true;
            for &s in &self.slots[k] {
                counts[s as usize] += 1;
            }
        }
        kept
    }

    /// The points and observations kept at `limit`.
    pub fn rung(&self, limit: u32) -> Rung {
        let kept = self.kept(limit);
        let (mut points, mut observations) = (0, 0);
        for (s, _) in self.slots.iter().zip(&kept).filter(|(_, k)| **k) {
            points += 1;
            observations += s.len() as u64;
        }
        Rung { limit, points, observations }
    }

    /// The tracks (indices of the input, ascending) that the adjustment leaves out at `limit`.
    pub fn deferred(&self, limit: u32) -> Vec<usize> {
        let kept = self.kept(limit);
        let mut out: Vec<usize> =
            self.order.iter().zip(&kept).filter(|(_, k)| !**k).map(|(t, _)| *t).collect();
        out.sort_unstable();
        out
    }

    /// The most tracks of one image.
    fn most_per_image(&self) -> u32 {
        let mut counts = vec![0u32; self.images];
        for s in self.slots.iter().flatten() {
            counts[*s as usize] += 1;
        }
        counts.into_iter().max().unwrap_or(0)
    }
}

/// The ladder of a group, highest limit first: from [`FLOOR`] up by √2 while below the most
/// tracks of an image, each rung only where it keeps fewer observations than the one above it
/// (and than the whole set).
pub fn ladder(tracks: &GroupTracks) -> Vec<Rung> {
    let most = tracks.most_per_image();
    let mut limits = Vec::new();
    let mut k = 0i32;
    loop {
        let l = (f64::from(FLOOR) * std::f64::consts::SQRT_2.powi(k)).round() as u32;
        if l >= most {
            break;
        }
        limits.push(l);
        k += 1;
    }
    let whole: u64 = tracks.slots.iter().map(|s| s.len() as u64).sum();
    let mut out: Vec<Rung> = Vec::new();
    for l in limits.into_iter().rev() {
        let r = tracks.rung(l);
        let above = out.last().map_or(whole, |a| a.observations);
        if r.observations < above {
            out.push(r);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_sfm::{ImageIn, ObsIn, SensorIn, SensorStart, TrackIn};

    fn track(id: u32, images: &[u32]) -> TrackIn {
        TrackIn {
            id,
            selected: true,
            stationary: false,
            obs: images
                .iter()
                .map(|&i| ObsIn {
                    image: i,
                    pixel: [10.0 + f64::from(id % 7), 20.0],
                    scale: 1.0,
                    ..ObsIn::default()
                })
                .collect(),
        }
    }

    fn input(tracks: Vec<TrackIn>, sensors: &[usize]) -> SfmInput {
        let n = sensors.iter().max().map_or(0, |m| m + 1);
        let sensor = || SensorIn {
            model: Default::default(),
            width: 100,
            height: 80,
            terms: Default::default(),
            states: Default::default(),
            start: SensorStart::Usable,
        };
        SfmInput {
            images: sensors.iter().enumerate().map(|(i, &s)| ImageIn { id: i as u32, sensor: s }).collect(),
            sensors: (0..n).map(|_| sensor()).collect(),
            tracks,
            ..SfmInput::default()
        }
    }

    /// The rule's guarantee (each image keeps min(limit, its tracks)) and the kept-always class:
    /// a reduction that broke either would leave an image weaker than the stated minimum, or
    /// cut the ties between merged sub-models.
    #[test]
    fn every_image_keeps_its_minimum_and_borders_stay() {
        // Images 0..6; sub-models {0,1,2} and {3,4,5}. Many short tracks inside each half, a few
        // across the border (2-3), long tracks first in the order.
        let mut tracks = Vec::new();
        let mut id = 0;
        for a in 0..6u32 {
            for _ in 0..40 {
                let b = if a % 3 == 2 { a - 1 } else { a + 1 };
                tracks.push(track(id, &[a, b]));
                id += 1;
            }
        }
        for _ in 0..5 {
            tracks.push(track(id, &[2, 3]));
            id += 1;
        }
        let input = input(tracks, &[0; 6]);
        let images: BTreeSet<u32> = (0..6).collect();
        let parts: BTreeMap<u32, u32> = (0..6).map(|i| (i, u32::from(i >= 3))).collect();
        let g = GroupTracks::new(&input, &images, &parts);
        for limit in [1, 3, 10, 30] {
            let deferred: BTreeSet<usize> = g.deferred(limit).into_iter().collect();
            let mut per_image = [0u32; 6];
            let mut all = [0u32; 6];
            for (ti, t) in input.tracks.iter().enumerate() {
                for o in &t.obs {
                    all[o.image as usize] += 1;
                    if !deferred.contains(&ti) {
                        per_image[o.image as usize] += 1;
                    }
                }
                if t.obs.iter().any(|o| o.image == 2) && t.obs.iter().any(|o| o.image == 3) {
                    assert!(!deferred.contains(&ti), "border track {ti} left out at {limit}");
                }
            }
            for i in 0..6 {
                assert!(per_image[i] >= limit.min(all[i]), "image {i} at {limit}: {per_image:?}");
            }
            let r = g.rung(limit);
            assert_eq!(r.points as usize + deferred.len(), input.tracks.len());
        }
        // No partition: the border tracks compete like the others.
        let open = GroupTracks::new(&input, &images, &BTreeMap::new());
        assert!(open.deferred(1).iter().any(|&t| t >= 240));
    }

    /// The cells' share: an image whose long tracks all lie near its centre still keeps its
    /// share of tracks in every cell. A rule that kept the long central tracks first left the corners nearly empty,
    /// and the calibration fitted on the rest bent the block (pxc-4zbf, gopro-415).
    #[test]
    fn every_cell_keeps_its_share() {
        // Images 0..4, 100 x 80. Long tracks (all four images) near the centres, short tracks
        // (two images) spread over the 16 cells of images 0 and 1.
        let at = |id: u32, images: &[u32], x: f64, y: f64| {
            let mut t = track(id, images);
            for o in &mut t.obs {
                o.pixel = [x, y];
            }
            t
        };
        let mut tracks = Vec::new();
        for k in 0..400 {
            tracks.push(at(k, &[0, 1, 2, 3], 50.0 + f64::from(k % 5), 40.0));
        }
        for k in 0..320u32 {
            let c = k % 16;
            let (x, y) = (f64::from(c % 4) * 25.0 + 3.0, f64::from(c / 4) * 20.0 + 3.0);
            tracks.push(at(400 + k, &[0, 1], x, y));
        }
        let input = input(tracks, &[0; 4]);
        let g = GroupTracks::new(&input, &(0..4).collect(), &BTreeMap::new());
        let limit = 160;
        let deferred: BTreeSet<usize> = g.deferred(limit).into_iter().collect();
        let mut per_cell = [0u32; 16];
        for t in input.tracks.iter().enumerate().filter(|(ti, _)| !deferred.contains(ti)).map(|(_, t)| t) {
            let o = &t.obs[0];
            per_cell[cell_bit(&nalgebra::Vector2::new(o.pixel[0], o.pixel[1]), 100, 80).trailing_zeros()
                as usize] += 1;
        }
        // Image 0: each cell keeps ⌈160 / 16⌉ = 10 (the corner cells hold 20 short tracks each).
        assert!(per_cell.iter().all(|&n| n >= 10), "{per_cell:?}");
    }

    /// The ladder goes down to the floor and each rung keeps fewer observations than the one
    /// above: the planner takes the first that fits, so a rung out of order would cut more than
    /// the memory needs.
    #[test]
    fn the_ladder_falls_to_the_floor() {
        // Two images sharing 5,000 two-view tracks, a third sharing 600 with the first.
        let mut tracks: Vec<TrackIn> = (0..5000).map(|k| track(k, &[0, 1])).collect();
        tracks.extend((5000..5600).map(|k| track(k, &[0, 2])));
        let input = input(tracks, &[0, 0, 0]);
        let g = GroupTracks::new(&input, &(0..3).collect(), &BTreeMap::new());
        let rungs = ladder(&g);
        let limits: Vec<u32> = rungs.iter().map(|r| r.limit).collect();
        assert_eq!(limits.last(), Some(&FLOOR));
        assert!(limits.windows(2).all(|w| w[0] > w[1]) && limits[0] < 5600);
        assert!(rungs.windows(2).all(|w| w[0].observations > w[1].observations));
        // At the floor image 1 keeps 1,000 of its tracks and image 2 all 600 of its own.
        assert_eq!(rungs.last().map(|r| r.points), Some(1600));
        // An image set with no image above the floor has no ladder.
        let small = GroupTracks::new(&input, &[0, 2].into_iter().collect(), &BTreeMap::new());
        assert!(ladder(&small).is_empty());
    }
}
