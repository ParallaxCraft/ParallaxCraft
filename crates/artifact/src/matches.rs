//! The layer 1 schemas of the product `matches` of the match stage (C2; plans/fv/sparse.md
//! §5.2 "Key point record", §5.4; plans/fv/platform.md §3.4). Each artifact kind is a
//! container: chunk 1 holds a header in canonical JSON (RFC 8785), the other chunks hold
//! fixed-size little-endian records. Ids of key points, locations, and tracks are local to
//! their artifact (plans/plan.md §3.8 "Ids"). No kind holds a job identity, a time, or a path;
//! the features of an image are keyed by its source content and region, never by its image id
//! (plans/fv/platform.md §3.4 "Tables").
//!
//! | Kind | Chunks | Record order |
//! | --- | --- | --- |
//! | `c02.features` | 1 header, 2 key points (28 B), 3 descriptors (128 B) | by location id, then orientation peak |
//! | `c02.pairs` | 1 the pair list | pairs by (a, b), a < b |
//! | `c02.candidates` | 1 header, 2 matches (28 B) | by location a |
//! | `c02.verified` | 1 header, 2 inlier matches (28 B), 3 (optional) one guided flag per inlier (1 B) | by location a |
//! | `c02.tracks` | 1 header, 2 observations (24 B), 3 track spans (8 B), 4 (optional) one stationary flag per track (1 B) | by track, then image index |
//! | `c02.selection` | 1 header, 2 one flag per track (1 B) | by track |
//! | `c02.global` | 1 header, 2 the global descriptor (2 B per component) | by component |
//!
//! Positions are in the stored pixel grid with the centre of the first pixel at (0, 0)
//! (`docs/conventions.md`); σ is the scale-space σ of the key point in full-image pixels, the
//! feature scale (plans/plan.md Appendix C).

use parallaxcraft_types::canonical::{CanonicalError, to_canonical_json};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{ContentHash, ImageId, Pose, SensorId, u64_text};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::container::{ContainerWriter, Head, ReadBudget, ReadError, ReferenceKind, WriteError};
use crate::schema::{ANY_SIZE, ChunkSpec, Schema};

pub const FEATURES_KIND: &str = "c02.features";
pub const PAIRS_KIND: &str = "c02.pairs";
pub const CANDIDATES_KIND: &str = "c02.candidates";
pub const VERIFIED_KIND: &str = "c02.verified";
pub const TRACKS_KIND: &str = "c02.tracks";
pub const SELECTION_KIND: &str = "c02.selection";
pub const GLOBAL_KIND: &str = "c02.global";
/// The start record of the focal-start search of one sensor (canonical JSON, [`FocalStart`]).
pub const FOCAL_KIND: &str = "c02.focal";

/// The descriptor length: 128 values of 8 bits.
pub const DESCRIPTOR_LEN: usize = 128;
const KEYPOINT_LEN: usize = 28;
const MATCH_LEN: usize = 28;
const OBSERVATION_LEN: usize = 24;
const SPAN_LEN: usize = 8;
/// The largest key point count of one image.
pub const MAX_KEYPOINTS: u64 = 1 << 22;
/// The largest record count of the block-scope kinds: their records name each other by 32-bit
/// numbers. Their headers and references grow with the photo set ([`ANY_SIZE`]).
pub const MAX_RECORDS: u64 = u32::MAX as u64;
const HEADER_BYTES: u64 = 16 << 20;

const fn header(max_bytes: u64) -> ChunkSpec {
    ChunkSpec { id: 1, name: "header", required: true, max_elements: 1, max_bytes, element_size: None }
}

const fn records(id: u32, name: &'static str, max: u64, size: u64) -> ChunkSpec {
    ChunkSpec { id, name, required: true, max_elements: max, max_bytes: max * size, element_size: Some(size) }
}

pub const FEATURES_SCHEMA: Schema = Schema {
    kind: FEATURES_KIND,
    version: 1,
    chunks: &[
        header(HEADER_BYTES),
        records(2, "keypoints", MAX_KEYPOINTS, KEYPOINT_LEN as u64),
        records(3, "descriptors", MAX_KEYPOINTS, DESCRIPTOR_LEN as u64),
    ],
    max_references: 0,
    record_order: "key points by location id, then by orientation peak; descriptors in key point order",
};

pub const PAIRS_SCHEMA: Schema = Schema {
    kind: PAIRS_KIND,
    version: 1,
    chunks: &[header(ANY_SIZE)],
    max_references: ANY_SIZE,
    record_order: "images ascending; pairs by (a, b) with a < b",
};

pub const CANDIDATES_SCHEMA: Schema = Schema {
    kind: CANDIDATES_KIND,
    version: 1,
    chunks: &[header(HEADER_BYTES), records(2, "matches", MAX_KEYPOINTS, MATCH_LEN as u64)],
    max_references: 0,
    record_order: "matches by location a (each location at most once on each side)",
};

/// An optional chunk of one byte per record: absent when every flag is 0, so a result with no
/// flag set has the bytes it had before the chunk existed.
const fn flags(id: u32, name: &'static str, max: u64) -> ChunkSpec {
    ChunkSpec { id, name, required: false, max_elements: max, max_bytes: max, element_size: Some(1) }
}

pub const VERIFIED_SCHEMA: Schema = Schema {
    kind: VERIFIED_KIND,
    version: 1,
    chunks: &[
        header(HEADER_BYTES),
        records(2, "inliers", MAX_KEYPOINTS, MATCH_LEN as u64),
        flags(3, "guided", MAX_KEYPOINTS),
    ],
    max_references: 0,
    record_order: "inlier matches in candidate order (by location a); guided flags in inlier order",
};

pub const TRACKS_SCHEMA: Schema = Schema {
    kind: TRACKS_KIND,
    version: 1,
    chunks: &[
        header(ANY_SIZE),
        records(2, "observations", MAX_RECORDS, OBSERVATION_LEN as u64),
        records(3, "tracks", MAX_RECORDS, SPAN_LEN as u64),
        flags(4, "stationary", MAX_RECORDS),
    ],
    max_references: ANY_SIZE,
    record_order: "observations by track id, then image index; tracks by id (by their first observation (image index, location)); stationary flags by track id",
};

pub const SELECTION_SCHEMA: Schema = Schema {
    kind: SELECTION_KIND,
    version: 1,
    chunks: &[header(ANY_SIZE), records(2, "selected", MAX_RECORDS, 1)],
    max_references: 1,
    record_order: "one flag per track, by track id",
};

/// The most components of a global descriptor (k centres of [`DESCRIPTOR_LEN`]).
pub const MAX_GLOBAL_LEN: u64 = 1 << 20;

pub const GLOBAL_SCHEMA: Schema = Schema {
    kind: GLOBAL_KIND,
    version: 1,
    chunks: &[header(HEADER_BYTES), records(2, "components", MAX_GLOBAL_LEN, 2)],
    max_references: 0,
    record_order: "components by centre, then by descriptor component",
};

/// An artifact of this module that cannot be written or read.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MatchesError {
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Canonical(#[from] CanonicalError),
    /// The content breaks a rule of its kind.
    #[error("the {kind} content is not valid: {detail}")]
    Content { kind: &'static str, detail: String },
}

fn content(kind: &'static str, detail: impl Into<String>) -> MatchesError {
    MatchesError::Content { kind, detail: detail.into() }
}

// ---------------------------------------------------------------------------------------------
// Key points and features.

/// One key point (sparse §5.2 "Key point record").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyPoint {
    /// Position in the stored grid, pixels.
    pub x: f32,
    pub y: f32,
    /// The scale-space σ in full-image pixels (the feature scale).
    pub sigma: f32,
    /// The detector response (|D| at the refined extremum).
    pub response: f32,
    /// The orientation, radians in [0, 2π), angle from the +u axis towards +v.
    pub orientation: f32,
    /// The location id: key points of one position share it.
    pub location: u32,
    /// The colour at the position (encoded 8-bit RGB; grey images repeat the value).
    pub colour: [u8; 3],
}

/// The header of a feature set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureHeader {
    /// The content hash of the source bytes.
    pub source: ContentHash,
    /// The usable source region artifact the detector used.
    pub region: ContentHash,
    pub width: u32,
    pub height: u32,
    /// The detector kernel and its version (`c2.features.sift/2`).
    pub method: String,
    /// The limit N of this image (0: all key points kept).
    #[serde(with = "u64_text")]
    pub limit: u64,
    /// The key points that passed the detector, before the limit.
    #[serde(with = "u64_text")]
    pub detected: u64,
    /// The count of locations.
    pub locations: u32,
}

/// The features of one image.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureSet {
    pub header: FeatureHeader,
    pub keypoints: Vec<KeyPoint>,
    /// One per key point.
    pub descriptors: Vec<[u8; DESCRIPTOR_LEN]>,
}

fn f32_at(b: &[u8], at: usize) -> f32 {
    let mut a = [0u8; 4];
    a.copy_from_slice(&b[at..at + 4]);
    f32::from_le_bytes(a)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    let mut a = [0u8; 4];
    a.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(a)
}

fn json<T: Serialize>(value: &T) -> Result<Vec<u8>, MatchesError> {
    Ok(to_canonical_json(value)?)
}

/// Reads a header. The canonical form is checked on the JSON text, before the typed reading:
/// a typed value may normalise on reading (a pose's quaternion), which changes no stored byte.
fn parse_json<T: DeserializeOwned>(kind: &'static str, bytes: &[u8]) -> Result<T, MatchesError> {
    let raw: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| content(kind, e.to_string()))?;
    if to_canonical_json(&raw)? != bytes {
        return Err(content(kind, "the header is not in canonical form"));
    }
    serde_json::from_value(raw).map_err(|e| content(kind, e.to_string()))
}

/// The flags of an optional one-byte chunk (empty when the chunk is absent); each byte 0 or 1.
fn decode_flags(
    kind: &'static str,
    c: &crate::container::Container<'_>,
    id: u32,
    budget: &ReadBudget,
) -> Result<Vec<bool>, MatchesError> {
    if c.entry(id).is_none() {
        return Ok(Vec::new());
    }
    flags_of(kind, &c.chunk(id, budget)?)
}

/// One flag a byte, each 0 or 1.
fn flags_of(kind: &'static str, bytes: &[u8]) -> Result<Vec<bool>, MatchesError> {
    bytes
        .iter()
        .map(|b| match b {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(content(kind, "a flag is neither 0 nor 1")),
        })
        .collect()
}

impl FeatureSet {
    /// Checks the rules of the kind: one descriptor per key point, finite positions and
    /// scales, location ids from 0 in key point order with no gap, and the header counts.
    pub fn check(&self) -> Result<(), MatchesError> {
        let k = FEATURES_KIND;
        if self.keypoints.len() != self.descriptors.len() {
            return Err(content(k, "one descriptor per key point"));
        }
        let mut next = 0u32;
        for p in &self.keypoints {
            if ![p.x, p.y, p.sigma, p.response, p.orientation].iter().all(|v| v.is_finite()) || p.sigma <= 0.0
            {
                return Err(content(k, "a key point is not finite"));
            }
            if p.location + 1 == next {
                continue;
            }
            if p.location != next {
                return Err(content(k, "location ids are not in order from 0"));
            }
            next += 1;
        }
        if next != self.header.locations {
            return Err(content(k, "the location count is not that of the header"));
        }
        if self.header.limit > 0 && self.keypoints.len() as u64 > self.header.limit {
            return Err(content(k, "more key points than the limit"));
        }
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        self.check()?;
        let mut points = Vec::with_capacity(self.keypoints.len() * KEYPOINT_LEN);
        for p in &self.keypoints {
            for v in [p.x, p.y, p.sigma, p.response, p.orientation] {
                points.extend_from_slice(&v.to_le_bytes());
            }
            points.extend_from_slice(&p.location.to_le_bytes());
            points.extend_from_slice(&p.colour);
            points.push(0);
        }
        let descriptors: Vec<u8> = self.descriptors.iter().flatten().copied().collect();
        let n = self.keypoints.len() as u64;
        let mut w = ContainerWriter::new(FEATURES_KIND, FEATURES_SCHEMA.version)?;
        w.chunk(1, 1, json(&self.header)?)?.chunk(2, n, points)?.chunk(3, n, descriptors)?;
        Ok(w.finish()?)
    }

    fn parse(
        bytes: &[u8],
        name: &ContentHash,
        budget: &ReadBudget,
        descriptors: bool,
    ) -> Result<Self, MatchesError> {
        let c = FEATURES_SCHEMA.open(bytes, name, budget)?;
        let mut set = Self::of_points(&c.chunk(1, budget)?, &c.chunk(2, budget)?)?;
        if descriptors {
            for r in c.chunk(3, budget)?.as_chunks::<DESCRIPTOR_LEN>().0 {
                set.descriptors.push(*r);
            }
            set.check()?;
        }
        Ok(set)
    }

    /// The set of its header and key-point chunks (no descriptors).
    fn of_points(header: &[u8], points: &[u8]) -> Result<Self, MatchesError> {
        let header: FeatureHeader = parse_json(FEATURES_KIND, header)?;
        let records = points.as_chunks::<KEYPOINT_LEN>().0;
        let mut keypoints = Vec::with_capacity(records.len());
        for r in records {
            if r[27] != 0 {
                return Err(content(FEATURES_KIND, "a reserved byte is not zero"));
            }
            keypoints.push(KeyPoint {
                x: f32_at(r, 0),
                y: f32_at(r, 4),
                sigma: f32_at(r, 8),
                response: f32_at(r, 12),
                orientation: f32_at(r, 16),
                location: u32_at(r, 20),
                colour: [r[24], r[25], r[26]],
            });
        }
        Ok(FeatureSet { header, keypoints, descriptors: Vec::new() })
    }

    /// The header and the key points (no descriptors) from the chunks 1 and 2 of a feature set,
    /// read by its checked `head` (a ranged read that leaves the descriptors on disk).
    pub fn decode_point_chunks(head: &Head, header: &[u8], points: &[u8]) -> Result<Self, MatchesError> {
        FEATURES_SCHEMA.check_head(head)?;
        Self::of_points(header, points)
    }

    /// Reads a feature set, checked against its name and its kind.
    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        Self::parse(bytes, name, budget, true)
    }

    /// Reads the header and the key points only (no descriptors), checked.
    pub fn decode_points(
        bytes: &[u8],
        name: &ContentHash,
        budget: &ReadBudget,
    ) -> Result<Self, MatchesError> {
        Self::parse(bytes, name, budget, false)
    }

    /// The first key point of each location, in location order.
    pub fn location_points(&self) -> Vec<KeyPoint> {
        let mut out: Vec<KeyPoint> = Vec::with_capacity(self.header.locations as usize);
        for p in &self.keypoints {
            if out.last().is_none_or(|q| q.location != p.location) {
                out.push(*p);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Pairs.

/// The pair selection mode (sparse §5.3): "All pairs", the pairs of a list the user gives, or a
/// selective mode: by capture order, by position (M1-04), by similarity, or combined (the union
/// of the modes the data supports, similarity always in it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairMode {
    AllPairs,
    List,
    Order,
    Position,
    Similarity,
    Combined,
}

/// The pair list of a stage generation (sparse §5.3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairList {
    pub mode: PairMode,
    /// The eligible images, ascending.
    pub images: Vec<ImageId>,
    /// Canonical pairs (smaller image id first), each once, by (a, b).
    pub pairs: Vec<[ImageId; 2]>,
    /// Why there is no pair, when there is none.
    pub reason: Option<String>,
    /// What a selective mode did; absent for "All pairs" and a list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<SelectionReport>,
}

/// The report of a selective mode (sparse §5.3 "Limit", "By order", "By position", "By
/// similarity", "Combined").
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionReport {
    /// The proposals asked of each image: the order window, or the k nearest.
    pub neighbours: u32,
    /// The most proposals of one image (B).
    pub budget: u32,
    /// By order: the window is closed into a loop in each group.
    pub closed_loop: bool,
    /// By order: each group of one camera body, in the order of the window.
    pub groups: Vec<OrderGroup>,
    /// By position: the images with no position, which proposed nothing and were proposed by
    /// none.
    pub without_position: Vec<ImageId>,
    /// The most pairs of one image (an image can be in more pairs than it proposed).
    pub most_pairs: u32,
    /// By similarity: the images with no global descriptor (too few features), which proposed
    /// nothing by similarity and were proposed by none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub without_descriptor: Vec<ImageId>,
    /// Combined: each source with its share of the budget and the proposals it made.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceProposals>,
    /// By similarity: the global descriptor of each image that has one, by image id. The pair
    /// list needs their bytes (the rescue pass compares them again).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub descriptors: Vec<ImageDescriptor>,
    /// The rescue pass, when the verified pairs left separate parts or parts on weak links (sparse
    /// §5.3 "Rescue pass").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rescue: Option<RescueReport>,
}

/// What the rescue pass did: the pairs it added between the parts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RescueReport {
    /// The most proposals of one image.
    pub budget: u32,
    /// The parts before the pass, without the weak links between them (an image with no verified
    /// pair is a part).
    #[serde(with = "u64_text")]
    pub parts: u64,
    /// The proposals that the cheap check compared.
    #[serde(with = "u64_text")]
    pub checked: u64,
    /// The pairs it chose to match in full, ascending; `pairs` of the list holds them too.
    pub added: Vec<[ImageId; 2]>,
}

/// The proposals of one source of the combined mode (sparse §5.3 "Limit").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceProposals {
    /// `order`, `position`, `similarity`, or `similarity_outside_window` (the part of
    /// similarity's share kept for images outside the order window).
    pub source: String,
    /// The stated share of the budget, in percent (of similarity's share, for the part outside
    /// the window).
    pub share_percent: u32,
    /// The proposals it made, over all images.
    #[serde(with = "u64_text")]
    pub proposals: u64,
}

/// The global descriptor artifact (`c02.global`) of an image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageDescriptor {
    pub image: ImageId,
    pub global: ContentHash,
}

/// A group of the order: one camera body, its images in order, and the key of the order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrderGroup {
    /// `serial:<body serial>` or `model:<make>/<model>` (empty parts when unknown).
    pub body: String,
    /// `capture_time` when every image of the group has one, else `label` (a natural sort).
    pub by: String,
    pub images: Vec<ImageId>,
}

impl PairList {
    /// Checks the canonical form: ascending unique images, pairs of listed images with a < b,
    /// strictly ascending.
    pub fn check(&self) -> Result<(), MatchesError> {
        let k = PAIRS_KIND;
        if self.images.windows(2).any(|w| w[0] >= w[1]) {
            return Err(content(k, "images are not unique and ascending"));
        }
        if self.pairs.windows(2).any(|w| w[0] >= w[1]) {
            return Err(content(k, "pairs are not unique and ascending"));
        }
        for [a, b] in &self.pairs {
            if a >= b || self.images.binary_search(a).is_err() || self.images.binary_search(b).is_err() {
                return Err(content(k, format!("({a}, {b}) is not a canonical pair of listed images")));
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        self.check()?;
        let mut w = ContainerWriter::new(PAIRS_KIND, PAIRS_SCHEMA.version)?;
        for d in self.selection.iter().flat_map(|s| &s.descriptors) {
            w.reference(d.global, ReferenceKind::NeedsBytes);
        }
        w.chunk(1, 1, json(self)?)?;
        Ok(w.finish()?)
    }

    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        let c = PAIRS_SCHEMA.open(bytes, name, budget)?;
        let list: PairList = parse_json(PAIRS_KIND, &c.chunk(1, budget)?)?;
        list.check()?;
        Ok(list)
    }
}

// ---------------------------------------------------------------------------------------------
// Candidate and verified matches.

/// A descriptor match between two locations, with its best key point pair and its distances
/// (squared Euclidean distances of the 8-bit descriptors, exact integers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CandidateMatch {
    pub location_a: u32,
    pub location_b: u32,
    /// The key point pair with the smallest distance (lower ids on a tie).
    pub feature_a: u32,
    pub feature_b: u32,
    /// The location distance d₁.
    pub d1: u32,
    /// The second-best location distance of location a over the locations of b.
    pub d2_a: u32,
    /// The second-best location distance of location b over the locations of a.
    pub d2_b: u32,
}

fn encode_matches(matches: &[CandidateMatch]) -> Vec<u8> {
    let mut out = Vec::with_capacity(matches.len() * MATCH_LEN);
    for m in matches {
        for v in [m.location_a, m.location_b, m.feature_a, m.feature_b, m.d1, m.d2_a, m.d2_b] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn decode_matches(rows: &[[u8; MATCH_LEN]]) -> Vec<CandidateMatch> {
    rows.iter()
        .map(|r| CandidateMatch {
            location_a: u32_at(r, 0),
            location_b: u32_at(r, 4),
            feature_a: u32_at(r, 8),
            feature_b: u32_at(r, 12),
            d1: u32_at(r, 16),
            d2_a: u32_at(r, 20),
            d2_b: u32_at(r, 24),
        })
        .collect()
}

fn check_matches(kind: &'static str, matches: &[CandidateMatch]) -> Result<(), MatchesError> {
    if matches.windows(2).any(|w| w[0].location_a >= w[1].location_a) {
        return Err(content(kind, "matches are not ordered by location a, each once"));
    }
    let mut b: Vec<u32> = matches.iter().map(|m| m.location_b).collect();
    b.sort_unstable();
    if b.windows(2).any(|w| w[0] == w[1]) {
        return Err(content(kind, "a location of b has two matches"));
    }
    Ok(())
}

/// The header of the candidate matches of one pair (sparse §5.4 "Candidate matches").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateHeader {
    /// The feature sets of image a and image b (a is the smaller image id of the pair).
    pub features_a: ContentHash,
    pub features_b: ContentHash,
    /// The search domain and method (`exact_full`: the full exact top-two search).
    pub search: String,
    /// The matcher kernel and its version.
    pub method: String,
    pub locations_a: u32,
    pub locations_b: u32,
}

/// The candidate matches of one pair: the mutual, ratio-tested location matches before
/// geometric verification. They need no calibration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidates {
    pub header: CandidateHeader,
    pub matches: Vec<CandidateMatch>,
}

impl Candidates {
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        check_matches(CANDIDATES_KIND, &self.matches)?;
        let mut w = ContainerWriter::new(CANDIDATES_KIND, CANDIDATES_SCHEMA.version)?;
        w.chunk(1, 1, json(&self.header)?)?.chunk(
            2,
            self.matches.len() as u64,
            encode_matches(&self.matches),
        )?;
        Ok(w.finish()?)
    }

    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        let c = CANDIDATES_SCHEMA.open(bytes, name, budget)?;
        let header = parse_json(CANDIDATES_KIND, &c.chunk(1, budget)?)?;
        let matches = decode_matches(c.chunk(2, budget)?.as_chunks().0);
        check_matches(CANDIDATES_KIND, &matches)?;
        Ok(Candidates { header, matches })
    }

    /// The header of candidates from their chunk 1, read by their checked `head` (a ranged read
    /// that leaves the matches on disk).
    pub fn decode_header_chunk(head: &Head, header: &[u8]) -> Result<CandidateHeader, MatchesError> {
        CANDIDATES_SCHEMA.check_head(head)?;
        parse_json(CANDIDATES_KIND, header)
    }
}

/// The kind of support of a verified pair (sparse §5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportKind {
    /// The essential matrix: a general scene with translation.
    General,
    /// A plane homography: a planar scene.
    Planar,
    /// Pure rotation: links images, never starts a reconstruction.
    Rotation,
}

/// The start calibration that verification used for one image: the sensor's start terms at
/// the stored size.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartCalibration {
    /// The camera model of the terms (absent when frame).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,
    pub width: u32,
    pub height: u32,
    pub terms: FrameTerms,
}

/// The outcome of verifying one pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum VerifyOutcome {
    /// A verified pair.
    Verified {
        support: SupportKind,
        /// The model of the support kind, row-major: E (`b_bᵀ E b_a = 0`), or the map H or R
        /// between rays (`b_b ~ sign · M b_a`).
        model: [f64; 9],
        /// The sign of a map (+1 for E).
        sign: f64,
        /// The chosen ladder level (0 = the widest threshold) and its threshold, pixels.
        level: u32,
        threshold_px: f64,
        /// The threshold of the stored inliers, pixels: at least `threshold_px` (the
        /// verification's kept inliers, wider than the ladder's level).
        inlier_threshold_px: f64,
        inliers: u32,
        /// The sample cap was reached before the stated confidence.
        weak: bool,
        /// The relative-pose hypotheses (`x_b = R x_a + t`, |t| = 1): the cheirality-checked
        /// one of E; every physically admissible one of a plane; none for a rotation.
        poses: Vec<Pose>,
        /// GRIC of E, H, and R (null for a model that was not found).
        gric: [Option<f64>; 3],
        /// The fundamental matrix on undistorted pixels (`x_bᵀ F x_a = 0`, row-major) when it
        /// gave the general support (two frame sensors, sparse §5.4 "Two-view geometry"); the
        /// model is then the essential matrix on rays (the two start calibrations) fitted to
        /// F's inliers, and the pose is its. Absent when
        /// E on rays gave it, or for another support. Boxed: the other variants stay small.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fundamental: Option<Box<[f64; 9]>>,
        /// GRIC of F (absent when it was not fitted).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gric_fundamental: Option<f64>,
        /// Inliers that guided matching found (sparse §5.4 "Guided matching"): counted apart,
        /// never evidence for a critical link.
        #[serde(default, skip_serializing_if = "is_zero")]
        guided: u32,
    },
    /// No verified geometry; a valid result with its reason.
    Unresolved { reason: String },
}

/// The header of a verified pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedHeader {
    pub candidates: ContentHash,
    pub features_a: ContentHash,
    pub features_b: ContentHash,
    /// The verification kernel and its version.
    pub method: String,
    /// The start calibration of each image; `None` for a sensor with no focal length.
    pub calibration_a: Option<StartCalibration>,
    pub calibration_b: Option<StartCalibration>,
    /// Candidates whose two points back-project in the valid image region.
    pub usable: u32,
    pub outcome: VerifyOutcome,
    /// The search that gave the verified matches when it is not the candidates' own: a pair of
    /// a strong-subset search that did not verify falls back to the full exact search in its
    /// verification (sparse §5.4, trial T-MATCH-0). `None`: the candidates' search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// The verification switches that are not the defaults (the C2 trial methods): the
    /// neighbour filter on the candidates (`pair_filter` = `neighbours`), and every usable match
    /// kept (`geometric_cut` = `off`). The verification again after a calibration change in C3
    /// verifies with the same rules (plans/fv/sparse.md §5.5).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pair_filter: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_geometric_cut: bool,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

/// A verified pair: its header and its inlier matches (empty when unresolved).
#[derive(Clone, Debug, PartialEq)]
pub struct Verified {
    pub header: VerifiedHeader,
    pub inliers: Vec<CandidateMatch>,
    /// One flag per inlier: found by guided matching. Empty when none is.
    pub guided: Vec<bool>,
}

impl Verified {
    /// The inliers that the descriptor search gave (not guided): the evidence of a link.
    pub fn searched(&self) -> u32 {
        (self.inliers.len() - self.guided.iter().filter(|g| **g).count()) as u32
    }

    fn check(&self) -> Result<(), MatchesError> {
        check_matches(VERIFIED_KIND, &self.inliers)?;
        if !self.guided.is_empty() && self.guided.len() != self.inliers.len() {
            return Err(content(VERIFIED_KIND, "the guided flags are not one per inlier"));
        }
        let guided_flags = self.guided.iter().filter(|g| **g).count() as u32;
        match &self.header.outcome {
            VerifyOutcome::Verified {
                inliers,
                model,
                sign,
                threshold_px,
                inlier_threshold_px,
                guided,
                ..
            } => {
                if *inliers as usize != self.inliers.len() {
                    return Err(content(VERIFIED_KIND, "the inlier count is not that of the inlier list"));
                }
                if *guided != guided_flags {
                    return Err(content(VERIFIED_KIND, "the guided count is not that of the guided flags"));
                }
                if !model.iter().chain([sign, threshold_px, inlier_threshold_px]).all(|v| v.is_finite()) {
                    return Err(content(VERIFIED_KIND, "the model is not finite"));
                }
            }
            VerifyOutcome::Unresolved { .. } => {
                if !self.inliers.is_empty() {
                    return Err(content(VERIFIED_KIND, "an unresolved pair has inliers"));
                }
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        self.check()?;
        let mut w = ContainerWriter::new(VERIFIED_KIND, VERIFIED_SCHEMA.version)?;
        w.chunk(1, 1, json(&self.header)?)?.chunk(
            2,
            self.inliers.len() as u64,
            encode_matches(&self.inliers),
        )?;
        if self.guided.iter().any(|g| *g) {
            w.chunk(3, self.guided.len() as u64, self.guided.iter().map(|g| u8::from(*g)).collect())?;
        }
        Ok(w.finish()?)
    }

    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        let c = VERIFIED_SCHEMA.open(bytes, name, budget)?;
        let header = parse_json(VERIFIED_KIND, &c.chunk(1, budget)?)?;
        let inliers = decode_matches(c.chunk(2, budget)?.as_chunks().0);
        let guided = decode_flags(VERIFIED_KIND, &c, 3, budget)?;
        let v = Verified { header, inliers, guided };
        v.check()?;
        Ok(v)
    }

    /// The header of a verified pair from its chunk 1, read by its checked `head` (a ranged read
    /// that leaves the inliers on disk): its outcome holds the inlier and guided counts.
    pub fn decode_header_chunk(head: &Head, header: &[u8]) -> Result<VerifiedHeader, MatchesError> {
        VERIFIED_SCHEMA.check_head(head)?;
        parse_json(VERIFIED_KIND, header)
    }
}

// ---------------------------------------------------------------------------------------------
// Tracks, view graph, and selection.

/// One image of the block, as the tracks name it by its index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackImage {
    pub image: ImageId,
    pub width: u32,
    pub height: u32,
    /// Its feature set; `None` when absent, with the reason.
    pub features: Option<ContentHash>,
    pub absent: Option<String>,
    pub locations: u32,
    pub keypoints: u32,
    /// Tracks that observe it.
    pub tracks: u32,
    /// Its key points cover less than half of the cells of its valid pixels (sparse §5.2
    /// "Checks"): a warning of the report.
    #[serde(default, skip_serializing_if = "is_false")]
    pub low_coverage: bool,
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// The state of a planned pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairState {
    /// A verified pair: a link of the view graph.
    Verified,
    /// No verified geometry (a valid result, with its reason).
    Unresolved,
    /// No result: an upstream item is absent (with its reason).
    Absent,
}

/// The state of a link of the view graph (sparse §5.4 "A pair test is not proof").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkState {
    /// An ordinary link: its matches join tracks.
    Accepted,
    /// A critical link, held until the reconstruction tests it against geometry built without
    /// it: its matches join no track.
    Provisional,
}

/// Why a link is critical (sparse §5.4 "Which links are critical"), in the order of the rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "class", rename_all = "snake_case", deny_unknown_fields)]
pub enum Critical {
    /// (1) A bridge of the graph between two groups with their own redundant support.
    Bridge,
    /// (3) A link across a cut of at most the stated count of links, both sides with redundant
    /// support.
    WeakCut { links: u32 },
    /// (4) A link outside the spanning forest whose forest path has more than the hop limit.
    LongLoop { hops: u32 },
}

/// One planned pair with its outcome; a verified pair is a link of the view graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairRecord {
    pub a: ImageId,
    pub b: ImageId,
    pub state: PairState,
    pub reason: Option<String>,
    pub candidates: Option<ContentHash>,
    pub verified: Option<ContentHash>,
    pub support: Option<SupportKind>,
    pub inliers: u32,
    pub weak: bool,
    pub link: Option<LinkState>,
    /// The link crosses a weak cut of the view graph of accepted links (the tie-point
    /// selection's class).
    pub weak_cut: bool,
    /// Inliers that guided matching found; `inliers − guided` is the link's evidence.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub guided: u32,
    /// The graph evidence of a provisional link.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critical: Option<Critical>,
}

/// A weak cut of the view graph (sparse §5.4 "Which links are critical", step (3)): a forest
/// edge whose cut has at most the stated count of links, both sides with redundant support.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeakCut {
    /// The forest edge that defines the cut.
    pub edge: [ImageId; 2],
    /// Links across the cut.
    pub links: u32,
    /// The images on one side of the cut (the forest subtree under the edge), ascending.
    pub side: Vec<ImageId>,
}

/// The outcome of the focal-start search of a sensor (sparse §5.1 "Start values", rule 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocalState {
    /// A start.
    Start,
    /// A start from fewer scoring pairs than the stated count.
    Weak,
    /// "Focal length not determined": a second peak or a wide peak; the best candidate is the
    /// start, and the widest threshold is used.
    NotDetermined,
    /// No pair gave a score: the sensor keeps "no focal length".
    NoFocalLength,
}

/// The start record of a sensor from the focal-start search of the match stage (sparse §5.4
/// "Calibration-start sequence"): a start value, never an estimate. The adjustment decides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FocalStart {
    pub sensor: SensorId,
    /// The round of the sequence (from 1) that searched it.
    pub round: u32,
    pub state: FocalState,
    /// The camera model of the start, and its terms: f, and the principal point at the centre
    /// of the image or of its circle (absent with no focal length).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,
    pub terms: Option<FrameTerms>,
    /// The diagonal field of view of the start, degrees.
    pub fov_deg: Option<f64>,
    /// The score of the start (the sum over pairs of min(inliers, cap)), and the pairs that gave
    /// a score.
    #[serde(with = "u64_text")]
    pub score: u64,
    pub pairs_scored: u32,
    /// The best score of the other model, when both were tested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other: Option<FocalCandidate>,
    /// Why the search ran (no focal length, or a metadata start none of whose pairs verified),
    /// and the reason of its state.
    pub why: String,
    pub reason: String,
}

/// One candidate of the focal-start search.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FocalCandidate {
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,
    pub fov_deg: f64,
    #[serde(with = "u64_text")]
    pub score: u64,
}

impl FocalStart {
    /// The start of the record; none with no focal length.
    pub fn start(&self) -> Option<FrameTerms> {
        if self.state == FocalState::NoFocalLength {
            return None;
        }
        self.terms.filter(|t| t.f.is_finite() && t.f > 0.0)
    }
}

/// The header of the tracks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TracksHeader {
    /// The tracks kernel and its version.
    pub method: String,
    pub images: Vec<TrackImage>,
    /// Every planned pair, by (a, b).
    pub pairs: Vec<PairRecord>,
    pub weak_cuts: Vec<WeakCut>,
    /// Verified matches joined into tracks.
    #[serde(with = "u64_text")]
    pub joined: u64,
    /// Verified matches rejected because they would put two locations of one image in a track.
    #[serde(with = "u64_text")]
    pub rejected: u64,
    /// Matches of accepted links left out of the tracks because an observation is on a masked
    /// pixel (the mask for tie points).
    #[serde(default, skip_serializing_if = "is_zero_u64", with = "u64_text")]
    pub masked: u64,
    /// The start records of the focal-start search, by sensor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<FocalStart>,
    /// With the mask for tie points: the valid pixels of each masked image (C1's usable region),
    /// whose excluded pixels no track observation is on. C3 applies them to the observations
    /// that its verification again adds (plans/fv/sparse.md §5.5). Empty when the mask is off.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tie_masks: Vec<(ImageId, ContentHash)>,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// One observation of a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    pub track: u32,
    /// The index of the image in [`TracksHeader::images`].
    pub image: u32,
    pub location: u32,
    /// The position and σ of the location.
    pub x: f32,
    pub y: f32,
    pub sigma: f32,
}

/// The tracks of the block with the view graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Tracks {
    pub header: TracksHeader,
    /// By track, then image index.
    pub observations: Vec<Observation>,
    /// The first observation and the length of each track.
    pub spans: Vec<(u32, u32)>,
    /// One flag per track: a stationary candidate (sparse §5.4 "Stationary tracks"). Empty when
    /// none is.
    pub stationary: Vec<bool>,
}

/// The rules of the kind on all but the observations, of which there are `observations`: spans
/// that cover them in order, every track at least two; one stationary flag per track, or none;
/// the images' counts; the pairs in order.
fn check_table(
    header: &TracksHeader,
    spans: &[(u32, u32)],
    stationary: &[bool],
    observations: u64,
) -> Result<(), MatchesError> {
    let k = TRACKS_KIND;
    let mut at = 0u64;
    for &(first, len) in spans {
        if u64::from(first) != at || len < 2 {
            return Err(content(k, "track spans do not cover the observations in order"));
        }
        at += u64::from(len);
    }
    if at != observations {
        return Err(content(k, "the spans do not hold the observations"));
    }
    if !stationary.is_empty() && stationary.len() != spans.len() {
        return Err(content(k, "the stationary flags are not one per track"));
    }
    for i in &header.images {
        let counted = i.keypoints >= i.locations && (i.features.is_some() || i.keypoints == 0);
        if i.features.is_some() == i.absent.is_some() || !counted {
            return Err(content(k, "an image has features and a reason of absence, or wrong counts"));
        }
    }
    if header.pairs.windows(2).any(|w| (w[0].a, w[0].b) >= (w[1].a, w[1].b)) {
        return Err(content(k, "pairs are not unique and ordered"));
    }
    Ok(())
}

/// The rules of the kind on the observations of track `id`: valid, by image index, at most one
/// per image.
fn check_track(id: usize, obs: &[Observation], images: u32) -> Result<(), MatchesError> {
    for (n, o) in obs.iter().enumerate() {
        if o.track as usize != id || o.image >= images || !(o.x.is_finite() && o.y.is_finite()) {
            return Err(content(TRACKS_KIND, "an observation is not valid"));
        }
        if n > 0 && obs[n - 1].image >= o.image {
            return Err(content(TRACKS_KIND, "a track has two observations of one image"));
        }
    }
    Ok(())
}

/// The tracks without their observations: what a reader that takes the observations in order
/// ([`TracksTable::observations`]) holds of them.
#[derive(Clone, Debug, PartialEq)]
pub struct TracksTable {
    pub header: TracksHeader,
    /// As [`Tracks::spans`] and [`Tracks::stationary`].
    pub spans: Vec<(u32, u32)>,
    pub stationary: Vec<bool>,
}

impl TracksTable {
    /// The chunk of the observations.
    pub const OBSERVATIONS: u32 = 2;

    /// The chunks that [`TracksTable::decode_chunks`] takes, of those that the tracks of `head`
    /// have: all but the observations.
    pub fn chunks_of(head: &Head) -> Vec<u32> {
        [1, 3, 4].into_iter().filter(|id| head.entry(*id).is_some()).collect()
    }

    /// The table from the chunks [`TracksTable::chunks_of`] of some tracks, read by their checked
    /// `head` (a ranged read that leaves the observations on disk).
    pub fn decode_chunks(head: &Head, chunks: &[impl AsRef<[u8]>]) -> Result<Self, MatchesError> {
        TRACKS_SCHEMA.check_head(head)?;
        let chunk = |k: usize| chunks.get(k).map_or(&[][..], AsRef::as_ref);
        let header = parse_json(TRACKS_KIND, chunk(0))?;
        let spans = chunk(1).as_chunks::<SPAN_LEN>().0.iter().map(|r| (u32_at(r, 0), u32_at(r, 4))).collect();
        let stationary = flags_of(TRACKS_KIND, chunk(2))?;
        let t = Self { header, spans, stationary };
        let observations = head.entry(Self::OBSERVATIONS).map_or(0, |e| e.element_count);
        check_table(&t.header, &t.spans, &t.stationary, observations)?;
        Ok(t)
    }

    /// The reader of the observations, from the first track.
    pub fn observations(&self) -> ObservationStream<'_> {
        ObservationStream { table: self, track: 0, obs: Vec::new(), rest: Vec::new() }
    }
}

/// Makes the tracks of the bytes of the observations as they come, one after the other, each
/// checked by the rules of the kind.
#[derive(Debug)]
pub struct ObservationStream<'a> {
    table: &'a TracksTable,
    /// The track that the next observation is of, and its observations so far.
    track: usize,
    obs: Vec<Observation>,
    /// The first bytes of an observation whose others have not come.
    rest: Vec<u8>,
}

impl ObservationStream<'_> {
    /// The next bytes; `each` takes every track that they complete, with its observations.
    pub fn feed(
        &mut self,
        mut bytes: &[u8],
        each: &mut dyn FnMut(u32, &[Observation]),
    ) -> Result<(), MatchesError> {
        if !self.rest.is_empty() {
            let (head, tail) = bytes.split_at(bytes.len().min(OBSERVATION_LEN - self.rest.len()));
            self.rest.extend_from_slice(head);
            bytes = tail;
            if self.rest.len() < OBSERVATION_LEN {
                return Ok(());
            }
            let whole = std::mem::take(&mut self.rest);
            self.records(&whole, each)?;
        }
        let whole = bytes.len() - bytes.len() % OBSERVATION_LEN;
        self.records(&bytes[..whole], each)?;
        self.rest.extend_from_slice(&bytes[whole..]);
        Ok(())
    }

    fn records(
        &mut self,
        bytes: &[u8],
        each: &mut dyn FnMut(u32, &[Observation]),
    ) -> Result<(), MatchesError> {
        let images = self.table.header.images.len() as u32;
        for r in bytes.as_chunks::<OBSERVATION_LEN>().0 {
            let len = self
                .table
                .spans
                .get(self.track)
                .ok_or_else(|| content(TRACKS_KIND, "observations outside a track"))?
                .1 as usize;
            self.obs.push(Observation {
                track: u32_at(r, 0),
                image: u32_at(r, 4),
                location: u32_at(r, 8),
                x: f32_at(r, 12),
                y: f32_at(r, 16),
                sigma: f32_at(r, 20),
            });
            if self.obs.len() == len {
                check_track(self.track, &self.obs, images)?;
                each(self.track as u32, &self.obs);
                self.track += 1;
                self.obs.clear();
            }
        }
        Ok(())
    }

    /// The end of the bytes: every track came whole.
    pub fn finish(self) -> Result<(), MatchesError> {
        if self.track != self.table.spans.len() || !self.obs.is_empty() || !self.rest.is_empty() {
            return Err(content(TRACKS_KIND, "a span leaves the observations"));
        }
        Ok(())
    }
}

impl Tracks {
    /// The rules of the kind: observations by track then image, every track at least two
    /// observations with at most one per image, spans that cover the observations in order.
    pub fn check(&self) -> Result<(), MatchesError> {
        check_table(&self.header, &self.spans, &self.stationary, self.observations.len() as u64)?;
        let images = self.header.images.len() as u32;
        for (id, &(first, len)) in self.spans.iter().enumerate() {
            let obs = self
                .observations
                .get(first as usize..first as usize + len as usize)
                .ok_or_else(|| content(TRACKS_KIND, "a span leaves the observations"))?;
            check_track(id, obs, images)?;
        }
        Ok(())
    }

    /// The container of the tracks. It takes them, so that the decoded observations are gone
    /// before the container is made: the tracks task holds the product's bytes once or twice, not
    /// three times (pxc-3jn9).
    pub fn encode(self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        self.check()?;
        let Tracks { header, observations, spans, stationary } = self;
        let count = observations.len() as u64;
        let mut obs = Vec::with_capacity(observations.len() * OBSERVATION_LEN);
        for o in &observations {
            obs.extend_from_slice(&o.track.to_le_bytes());
            obs.extend_from_slice(&o.image.to_le_bytes());
            obs.extend_from_slice(&o.location.to_le_bytes());
            for v in [o.x, o.y, o.sigma] {
                obs.extend_from_slice(&v.to_le_bytes());
            }
        }
        drop(observations);
        let mut span_bytes = Vec::with_capacity(spans.len() * SPAN_LEN);
        for (first, len) in &spans {
            span_bytes.extend_from_slice(&first.to_le_bytes());
            span_bytes.extend_from_slice(&len.to_le_bytes());
        }
        let mut w = ContainerWriter::new(TRACKS_KIND, TRACKS_SCHEMA.version)?;
        for i in &header.images {
            if let Some(f) = i.features {
                w.reference(f, ReferenceKind::NeedsBytes);
            }
        }
        for p in &header.pairs {
            for h in [p.candidates, p.verified].into_iter().flatten() {
                w.reference(h, ReferenceKind::NeedsBytes);
            }
        }
        for (_, mask) in &header.tie_masks {
            w.reference(*mask, ReferenceKind::NeedsBytes);
        }
        w.chunk(1, 1, json(&header)?)?.chunk(2, count, obs)?.chunk(3, spans.len() as u64, span_bytes)?;
        if stationary.iter().any(|s| *s) {
            w.chunk(4, stationary.len() as u64, stationary.iter().map(|s| u8::from(*s)).collect())?;
        }
        Ok(w.finish()?)
    }

    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        let c = TRACKS_SCHEMA.open(bytes, name, budget)?;
        let chunks: Vec<_> = TracksTable::chunks_of(c.head())
            .iter()
            .map(|id| c.chunk(*id, budget))
            .collect::<Result<_, _>>()?;
        let table = TracksTable::decode_chunks(c.head(), &chunks)?;
        let stored = c.chunk(TracksTable::OBSERVATIONS, budget)?;
        let mut observations = Vec::with_capacity(stored.len() / OBSERVATION_LEN);
        let mut stream = table.observations();
        stream.feed(&stored, &mut |_, obs| observations.extend_from_slice(obs))?;
        stream.finish()?;
        let TracksTable { header, spans, stationary } = table;
        Ok(Tracks { header, observations, spans, stationary })
    }
}

/// The selection of one image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageSelection {
    pub image: ImageId,
    /// Tracks that observe it.
    pub tracks: u32,
    /// Selected tracks that observe it.
    pub kept: u32,
    /// Kept above the limit (the bounded surplus).
    pub surplus: u32,
    /// It keeps fewer than the limit (it had fewer tracks).
    pub below_limit: bool,
}

/// The header of a selection (sparse §5.4 row "Tie-point limit"; D14.16).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionHeader {
    /// The tracks it selects from.
    pub tracks: ContentHash,
    /// The selection kernel and its version.
    pub method: String,
    /// The tie-point limit M (0 keeps all).
    pub limit: u32,
    #[serde(with = "u64_text")]
    pub kept: u64,
    /// Tracks of the weak-cut class.
    #[serde(with = "u64_text")]
    pub weak_cut_tracks: u64,
    pub images: Vec<ImageSelection>,
}

/// The tie-point selection: one flag per track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub header: SelectionHeader,
    pub selected: Vec<bool>,
}

impl Selection {
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        if self.selected.iter().filter(|s| **s).count() as u64 != self.header.kept {
            return Err(content(SELECTION_KIND, "the kept count is not that of the flags"));
        }
        let flags: Vec<u8> = self.selected.iter().map(|s| u8::from(*s)).collect();
        let mut w = ContainerWriter::new(SELECTION_KIND, SELECTION_SCHEMA.version)?;
        w.reference(self.header.tracks, ReferenceKind::NeedsBytes);
        w.chunk(1, 1, json(&self.header)?)?.chunk(2, flags.len() as u64, flags)?;
        Ok(w.finish()?)
    }

    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        let c = SELECTION_SCHEMA.open(bytes, name, budget)?;
        let header: SelectionHeader = parse_json(SELECTION_KIND, &c.chunk(1, budget)?)?;
        let mut selected = Vec::new();
        for b in c.chunk(2, budget)?.iter() {
            match b {
                0 => selected.push(false),
                1 => selected.push(true),
                _ => return Err(content(SELECTION_KIND, "a flag is not 0 or 1")),
            }
        }
        if selected.iter().filter(|s| **s).count() as u64 != header.kept {
            return Err(content(SELECTION_KIND, "the kept count is not that of the flags"));
        }
        Ok(Selection { header, selected })
    }
}

// ---------------------------------------------------------------------------------------------
// Global descriptors.

/// The header of a global descriptor (sparse §5.3 "By similarity").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalHeader {
    /// The feature set it was made from.
    pub features: ContentHash,
    /// The kernel, its version, and the codebook (`c2.global.vlad/1 k=64 codebook=<hex>`).
    pub method: String,
    /// The descriptors it aggregates.
    #[serde(with = "u64_text")]
    pub descriptors: u64,
}

/// The global descriptor of an image: a unit vector in 16-bit components (the scale is the
/// method's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalSet {
    pub header: GlobalHeader,
    pub values: Vec<i16>,
}

impl GlobalSet {
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), MatchesError> {
        let values: Vec<u8> = self.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut w = ContainerWriter::new(GLOBAL_KIND, GLOBAL_SCHEMA.version)?;
        w.chunk(1, 1, json(&self.header)?)?.chunk(2, self.values.len() as u64, values)?;
        Ok(w.finish()?)
    }

    pub fn decode(bytes: &[u8], name: &ContentHash, budget: &ReadBudget) -> Result<Self, MatchesError> {
        let c = GLOBAL_SCHEMA.open(bytes, name, budget)?;
        let header: GlobalHeader = parse_json(GLOBAL_KIND, &c.chunk(1, budget)?)?;
        let values = c.chunk(2, budget)?.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
        Ok(GlobalSet { header, values })
    }
}
