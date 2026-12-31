//! What the engine reads: sensors with their start calibrations (C1), images, tracks with the
//! selection, and verified pairs with their relative-pose hypotheses (C2). The stage adapter
//! maps the products into these types; the engine never reads an artifact.

use std::collections::{BTreeSet, HashMap};

use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTermStates, FrameTerms};
use serde::{Deserialize, Serialize};

use crate::PoseBits;

/// The start state of a sensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum SensorStart {
    /// A frame-model start calibration.
    Usable,
    /// No focal length (the match stage's search gave none): its images are in no verified
    /// pair, and join a part after the reconstruction by P4Pf from their candidate matches
    /// ([`WaitingIn`], [`crate::attach`]), else stay not oriented with this reason.
    NoFocalLength { reason: String },
}

/// A sensor: one calibration that its images share.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorIn {
    /// The camera model of the terms (absent when frame).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,
    pub width: u32,
    pub height: u32,
    pub terms: FrameTerms,
    pub states: FrameTermStates,
    pub start: SensorStart,
}

/// An eligible image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageIn {
    /// The local image id of the image list.
    pub id: u32,
    /// The index of its sensor in [`SfmInput::sensors`].
    pub sensor: usize,
}

/// One observation of a track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObsIn {
    pub image: u32,
    /// The pixel in the stored grid, the centre of the first pixel at (0, 0).
    pub pixel: [f64; 2],
    /// The feature scale in image pixels.
    pub scale: f64,
    /// The location id of the observation in the image's feature set: with the image and its
    /// feature set the identity of the observation, which outlives the track id (plans/fv/
    /// sparse.md §5.5 "Continuing an orientation", "Observation identity").
    #[serde(default)]
    pub location: u32,
    /// An observation that the orientation added to the track, which the matches product's track
    /// of this id does not hold: an observation of a joined track, a loop match, an attached
    /// image, or the track extension ([`crate::extend`]). The product states its pixel.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub added: bool,
}

/// The first id of a track that the orientation builds of matches that no track of the matches
/// product holds: a joined loop's link matches with no track at either end ([`crate::link`]).
/// Their observations are all marked [`ObsIn::added`], so the product states each pixel, as for
/// the new tracks of the verification again after a calibration change (which take ids after the
/// matches product's tracks, far below this).
pub const BUILT_TRACKS: u32 = 0x8000_0000;

/// The id of the next track that the orientation builds after `tracks` ([`BUILT_TRACKS`]).
pub fn next_built_track(tracks: &[TrackIn]) -> u32 {
    tracks.iter().map(|t| t.id).filter(|id| *id >= BUILT_TRACKS).max().map_or(BUILT_TRACKS, |m| m + 1)
}

/// A track: at most one observation per image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackIn {
    pub id: u32,
    /// In the tie-point selection of the match stage: only these are adjusted.
    pub selected: bool,
    pub obs: Vec<ObsIn>,
    /// A stationary candidate of the match stage (sparse §5.4 "Stationary tracks"): never
    /// selected here; the check after the reconstruction keeps it as a selected track, or
    /// removes it ([`crate::link`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stationary: bool,
}

/// The tracks of an input that the engine needs for a part of it, so that a run by parts reads
/// no others (pxc-jp5z). On its slice each step gives what it gives on every track: the order of
/// the tracks stays, and what is left out is never asked for.
#[derive(Clone, Debug)]
pub struct TrackSlice {
    /// Whether each image is in the part, by its id; `None`: every track.
    part: Option<Vec<bool>>,
    /// Whether a track is cut to the images of the part.
    cut: bool,
}

impl TrackSlice {
    /// Every track.
    pub fn whole() -> Self {
        Self { part: None, cut: false }
    }

    /// For the growth of `images` ([`crate::reconstruct_segment`]): their observations, of the
    /// tracks with two or more of them. Growth asks for no image but its own, and a track seen
    /// once in them is never a point.
    pub fn growth(images: &BTreeSet<u32>) -> Self {
        Self { part: Some(Self::flags(images)), cut: true }
    }

    /// For the end sequence of the group of `images` ([`crate::end_round`]) and the steps after
    /// it: the whole tracks with an observation in them. A published track names its
    /// observations outside the group too, and the track extension ([`crate::extend`]) and the
    /// verification again ([`crate::again`]) must know each location of an image that is in a
    /// track, also of a track seen once in the group.
    pub fn adjustment(images: &BTreeSet<u32>) -> Self {
        Self { part: Some(Self::flags(images)), cut: false }
    }

    fn flags(images: &BTreeSet<u32>) -> Vec<bool> {
        let mut flags = vec![false; images.last().map_or(0, |i| *i as usize + 1)];
        for &i in images {
            flags[i as usize] = true;
        }
        flags
    }

    /// Whether the slice can hold a track with an observation in `image`.
    pub fn asks(&self, image: u32) -> bool {
        self.part.as_ref().is_none_or(|p| p.get(image as usize).copied().unwrap_or(false))
    }

    /// Cuts the observations of a track to the slice; gives whether the track is in it.
    pub fn take(&self, obs: &mut Vec<ObsIn>) -> bool {
        if self.cut {
            obs.retain(|o| self.asks(o.image));
            obs.len() >= 2
        } else {
            self.part.is_none() || obs.iter().any(|o| self.asks(o.image))
        }
    }
}

/// The tracks of an input as the planning reads them (the view graph and its partition
/// ([`crate::partition`]), the sizes of the parts, the reduction of a large adjustment): of each
/// observation its image and the cell of the image's grid, 5 bytes where an [`ObsIn`] takes 40.
/// The plan is so made of tracks that pass one by one and are never held together (pxc-jp5z).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackImages {
    /// The width and height of each image.
    sizes: HashMap<u32, (u32, u32)>,
    ids: Vec<u32>,
    selected: Vec<bool>,
    /// The end of each track's observations in `images` and `cells`.
    ends: Vec<usize>,
    images: Vec<u32>,
    cells: Vec<u8>,
}

/// One track of [`TrackImages`].
#[derive(Clone, Copy, Debug)]
pub struct TrackImagesOf<'a> {
    pub id: u32,
    /// In the tie-point selection, and no stationary candidate.
    pub selected: bool,
    /// The images of its observations, in the order of the track.
    pub images: &'a [u32],
    /// The cell of the 4 × 4 grid of its image of each observation ([`crate::model::cell_bit`],
    /// its bit's number).
    pub cells: &'a [u8],
}

impl TrackImages {
    /// No track yet, of an input with these images and sensors.
    pub fn new(images: &[ImageIn], sensors: &[SensorIn]) -> Self {
        let size = |i: &ImageIn| sensors.get(i.sensor).map_or((1, 1), |s| (s.width, s.height));
        Self { sizes: images.iter().map(|i| (i.id, size(i))).collect(), ..Self::default() }
    }

    /// The tracks of an input that holds them.
    pub fn of(input: &SfmInput) -> Self {
        let mut out = Self::new(&input.images, &input.sensors);
        for t in &input.tracks {
            out.push(t);
        }
        out
    }

    /// The tracks in the order of their ids.
    pub fn by_id(self) -> Self {
        if self.ids.is_sorted() {
            return self;
        }
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by_key(|&k| self.ids[k]);
        let mut out = Self { sizes: self.sizes.clone(), ..Self::default() };
        for t in order.into_iter().map(|k| self.track(k)) {
            out.ids.push(t.id);
            out.selected.push(t.selected);
            out.images.extend_from_slice(t.images);
            out.cells.extend_from_slice(t.cells);
            out.ends.push(out.images.len());
        }
        out
    }

    /// The next track.
    pub fn push(&mut self, track: &TrackIn) {
        self.ids.push(track.id);
        self.selected.push(track.selected && !track.stationary);
        for o in &track.obs {
            let (w, h) = self.sizes.get(&o.image).copied().unwrap_or((1, 1));
            let pixel = nalgebra::Vector2::new(o.pixel[0], o.pixel[1]);
            self.images.push(o.image);
            self.cells.push(crate::model::cell_bit(&pixel, w, h).trailing_zeros() as u8);
        }
        self.ends.push(self.images.len());
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The observations of all tracks.
    pub fn observations(&self) -> usize {
        self.images.len()
    }

    /// The `k`-th track; panics past the last.
    pub fn track(&self, k: usize) -> TrackImagesOf<'_> {
        let range = if k == 0 { 0 } else { self.ends[k - 1] }..self.ends[k];
        TrackImagesOf {
            id: self.ids[k],
            selected: self.selected[k],
            images: &self.images[range.clone()],
            cells: &self.cells[range],
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = TrackImagesOf<'_>> {
        (0..self.len()).map(|k| self.track(k))
    }
}

/// The support kind of a verified pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportKind {
    General,
    Planar,
    /// Pure rotation: never a start candidate, no translation direction.
    Rotation,
}

/// A verified pair with its admissible relative-pose hypotheses (`x_b = R x_a + t`, |t| = 1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairIn {
    pub a: u32,
    pub b: u32,
    pub kind: SupportKind,
    pub inliers: u32,
    pub hypotheses: Vec<Pose>,
}

/// A provisional link of the match stage (a critical link, plans/fv/sparse.md §5.4 "Which links
/// are critical": its matches join no track) with its searched matches mapped to the tracks at
/// its two ends: each `(t_a, t_b)` is the track of the match's location in image `a` and the
/// track of its location in image `b`, both in the tie-point selection. Guided matches are
/// never evidence and are not here; a match whose location is in no selected track gives
/// nothing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkIn {
    pub a: u32,
    pub b: u32,
    /// Why the match stage held it (`bridge`, `weak_cut`, `long_loop`), for the report.
    pub class: String,
    /// The pairs of tracks, ascending, each once.
    pub tracks: Vec<(u32, u32)>,
    /// The relative-pose hypotheses of its verified pair (`x_b = R x_a + t`, |t| = 1), as
    /// [`PairIn::hypotheses`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hypotheses: Vec<Pose>,
    /// Its other searched matches: those with an end in no selected track. A loop of parts that
    /// no link alone joins is decided on them too ([`crate::loops`]); they join no track before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free: Vec<LinkMatch>,
}

/// One searched match of a provisional link with an end in no selected track: each end its
/// pixel and feature scale, and the selected track at its location, if any.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkMatch {
    pub pixel_a: [f64; 2],
    pub scale_a: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_a: Option<u32>,
    /// The location id of the end in image a ([`ObsIn::location`]).
    #[serde(default)]
    pub location_a: u32,
    pub pixel_b: [f64; 2],
    pub scale_b: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_b: Option<u32>,
    #[serde(default)]
    pub location_b: u32,
}

/// One candidate match of an image with no calibration start: the match's location in this
/// image (its pixel and feature scale) and the selected track at its location in the other
/// image.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaitMatch {
    pub location: u32,
    pub pixel: [f64; 2],
    pub scale: f64,
    pub track: u32,
}

/// An image of a sensor with no focal length and its candidate matches to images with a start
/// (plans/fv/sparse.md §5.5 "Images with no calibration start"): they give pose hypotheses only
/// and join no track before the pose passes ([`crate::attach`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaitingIn {
    pub image: u32,
    /// Ascending by (location, track), each once.
    pub matches: Vec<WaitMatch>,
}

/// The whole input of the orientation stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SfmInput {
    pub sensors: Vec<SensorIn>,
    pub images: Vec<ImageIn>,
    pub tracks: Vec<TrackIn>,
    pub pairs: Vec<PairIn>,
    /// The provisional links, decided after the reconstruction ([`crate::link`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<LinkIn>,
    /// The images with no calibration start, tried after the reconstruction ([`crate::attach`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waiting: Vec<WaitingIn>,
    /// The image pairs (a < b) of the edges of the loops that the link task joined
    /// ([`crate::loops`]): their two-view points need no third image, as the joint decision
    /// checked their matches. Empty in the plan before the link task.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loop_pairs: Vec<(u32, u32)>,
    /// The base of a continued orientation (the C3 step setting `start` = `continue`): `None`
    /// for a new start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<BaseIn>,
}

/// The base of a continued orientation as the engine reads it (plans/fv/sparse.md §5.5
/// "Continuing an orientation"): the published orientation that the run grows from. The plan
/// task of the stage decides which base cameras are kept, which images are targets, and which
/// tracks are changed; the engine holds what is kept and never reads the base product.
///
/// A continued state holds the kept cameras that observe a changed track (their poses are never
/// variables), the changed tracks (the only tracks it triangulates: a kept track keeps the base's
/// point, outside the state), and the images that the run orients. The terms of a sensor that
/// the base calibrated are held at the base's values ([`SensorIn::terms`] are those values: one
/// calibration of a sensor in the base, as its adjustment groups share a sensor's free terms).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseIn {
    /// The base components that keep a camera, in the order of the base product.
    pub components: Vec<BaseComponentIn>,
    /// The images that the run orients (targets), ascending.
    pub targets: Vec<u32>,
    /// The changed tracks, by id, ascending: an observation in a target, or split or joined
    /// against the base. They are triangulated again; a track that is neither changed nor kept
    /// gets no point.
    pub changed: Vec<u32>,
    /// The sensors (indices) whose terms the base calibrated: held at the base's values.
    pub sensors: Vec<usize>,
}

/// One base component as a continued run reads it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseComponentIn {
    /// The local id of the component in the base product.
    pub id: u32,
    /// The gauge reference image of the component (local index), when it is kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<u32>,
    /// The kept cameras, ascending by image.
    pub cameras: Vec<BaseCamera>,
    /// The base points of the changed tracks that hold exactly one base point of this component,
    /// by track: the start value of the track's point and the base's support set (the kept-base
    /// check counts the base support of a kept camera on changed tracks).
    pub changed: Vec<BasePoint>,
}

/// A kept camera.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseCamera {
    pub image: u32,
    /// The base pose by its bits ([`crate::pose_bits`]): a kept pose is the base's bit for bit.
    pub pose: PoseBits,
    /// Its own principal-point offset (C3 `principal_point` = `photo`).
    #[serde(default, skip_serializing_if = "is_zero_offset")]
    pub principal: [f64; 2],
    /// Its own focal-length offset (C3 `focal_length` = `photo`).
    #[serde(default, skip_serializing_if = "is_zero_focal")]
    pub focal: f64,
    /// Its support observations on kept points, and the cells of a 4 × 4 image grid that they
    /// cover: the part of its final support that is outside the state (the pose-validity rule
    /// counts both parts).
    pub kept_support: u32,
    pub kept_cells: u16,
}

fn is_zero_offset(d: &[f64; 2]) -> bool {
    *d == [0.0, 0.0]
}

fn is_zero_focal(d: &f64) -> bool {
    *d == 0.0
}

/// The base point of a changed track.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasePoint {
    pub track: u32,
    pub x: [f64; 3],
    /// The base's support images (local indices), ascending.
    pub support: Vec<u32>,
}
