//! The inventory of the block (the payload of the `image_list` product) and its reduce: how
//! the results of one ingest run and the inventory before it become image records, sensors,
//! and one report line for each file. A pure function of its inputs: groups, labels, order,
//! and ids never depend on the walk or the batch order (D24).

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_image::circle::CircleEvidence;
use parallaxcraft_meta::start::{NoFocalReason, StartNote, resolve};
use parallaxcraft_meta::{CaptureMetadata, PixelLayout, sensor_key};
use parallaxcraft_types::sensor::{
    CameraModelKind, CaptureMedium, FrameTerm, Sensor, SensorKey, StartSource,
};
use parallaxcraft_types::{ContentHash, ExcludedImages, ImageId, SensorEdits, SensorId, UseChanged};
use serde::{Deserialize, Serialize};

/// What the pixels and the metadata of one file give: a function of its bytes, the decoder,
/// and the kernels only (no path, time, or id), so the file hash with [`ImageContent::decoder`]
/// and [`ImageContent::kernel`] is its key.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageContent {
    /// The hash of the bytes that were read and checked.
    pub hash: ContentHash,
    /// The decoder version (the decode profile of the MVP: JPEG, stored grid, own sample type).
    pub decoder: String,
    /// The version of the thumbnail and image circle kernels.
    pub kernel: u32,
    /// `jpeg`.
    pub format: String,
    /// The stored pixel grid, from the decoded frame header (never from Exif tags).
    pub width: u32,
    pub height: u32,
    pub bands: u8,
    pub bit_depth: u8,
    pub metadata: CaptureMetadata,
    /// A JPEG in the display grid (plain artifact).
    pub thumbnail: ContentHash,
    pub thumbnail_size: [u32; 2],
    /// The image circle that the photo shows (a circular fisheye frame), when it shows one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circle: Option<CircleEvidence>,
    /// The decode profile of the bytes (plans/fv/formats.md §7.5), from their headers: what the
    /// plans of the stages that decode the photo size their tasks by. Absent for a content
    /// record of an earlier version (the plans then count the profile that bounds its size).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<parallaxcraft_image::DecodeProfile>,
}

impl ImageContent {
    /// The decode profile of the photo: its own, or the bound of its size.
    pub fn decode_profile(&self) -> parallaxcraft_image::DecodeProfile {
        self.profile.unwrap_or_else(|| {
            parallaxcraft_image::DecodeProfile::bound(self.width, self.height, self.bands, self.bit_depth)
        })
    }

    pub fn layout(&self) -> PixelLayout {
        PixelLayout { width: self.width, height: self.height, bands: self.bands, bit_depth: self.bit_depth }
    }
}

/// Where the bytes of an image were found: access data, never part of a key. In the stored
/// inventory it is empty (the `sources` payload holds it, [`SourceMap`]); [`super::read_inventory`]
/// of a product fills it in.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceLocation {
    pub root: String,
    /// Relative to the root, with `/`.
    pub path: String,
}

impl SourceLocation {
    pub fn is_empty(&self) -> bool {
        self.root.is_empty() && self.path.is_empty()
    }
}

/// A source root of the source map: its path when the ingest listed it and its stored identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapRoot {
    pub path: String,
    pub identity: String,
}

/// Where one image's bytes are.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageSource {
    pub image: ImageId,
    pub source: SourceLocation,
}

/// The `sources` payload of the image list (D14.11): where the bytes of each image are, and the
/// report of the listing. Access data: no task key and no product that a stage reads covers it,
/// so a relink to the same bytes writes a new source map and keeps every key.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceMap {
    /// The source roots, in the order of the block.
    pub roots: Vec<MapRoot>,
    /// By image id: the images with a location.
    pub images: Vec<ImageSource>,
    /// Every file of the listing once, by root and path.
    pub files: Vec<FileReport>,
    /// The images that a relink searched for and did not find: they keep the mark "source not
    /// found" until an ingest lists them again (it reports them `not_listed` while they stay
    /// missing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_found: Vec<ImageId>,
}

/// The identity of a frame extracted from a video (M2-15): empty in the MVP.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoFrame {
    pub video: ContentHash,
    pub stream: u32,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub ordinal: u64,
}

/// The state of an image record after this ingest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImageOutcome {
    /// The bytes were read and checked in this ingest.
    Ok,
    /// Other bytes are now at the path of this image: the record keeps its bytes and identity,
    /// and is not eligible until the user decides (plans/plan.md §3.4: never a new identity in
    /// silence).
    SourceChanged { now: ContentHash },
    /// This ingest did not find the bytes of the image in the listed folders.
    NotListed,
}

/// One image record of the inventory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageRecord {
    /// The persistent image id: given once, kept by every later ingest.
    pub id: ImageId,
    /// The physical image: `content:<hash>` for a photo (a video frame will have its frame
    /// identity).
    pub physical: String,
    #[serde(default, skip_serializing_if = "SourceLocation::is_empty")]
    pub source: SourceLocation,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub bytes: u64,
    pub frame: Option<VideoFrame>,
    /// Unique in the block; given at the first ingest and never changed by a later one.
    pub label: String,
    pub sensor: SensorId,
    /// The usable source region (its own artifact): the whole image, or its valid pixels with a
    /// mask or an image circle, which act in detection (C2).
    pub region: ContentHash,
    /// Native processing uses this record.
    pub eligible: bool,
    /// The eligible record with the lowest id of the same physical image.
    pub representative: Option<ImageId>,
    pub outcome: ImageOutcome,
    pub content: ImageContent,
    /// The mask of the image, when the block imports masks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<MaskState>,
}

/// The mask of an image (the block's mask import, plans/fv/formats.md §7.5 row "Masks").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum MaskState {
    /// The mask file acts: its source hash, and the number of pixels it excludes.
    Used {
        file: String,
        hash: ContentHash,
        #[serde(with = "parallaxcraft_types::u64_text")]
        excluded: u64,
    },
    /// No file of the pattern for this image: the image has no mask.
    NoFile { file: String },
    /// The file is refused (wrong size, swapped size, layout, undecodable): the image has no
    /// mask, and the inventory is partial.
    Refused { file: String, code: String, detail: String },
}

/// The image circle of a sensor (plans/fv/sparse.md §5.1 "Usable source region").
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorCircle {
    /// The centre in the stored grid, pixels.
    pub centre: [f64; 2],
    pub radius: f64,
}

/// A sensor of the inventory, with where its start came from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorRecord {
    /// The terms are the start values (f, and b1 when the focal-plane resolution frees it);
    /// f is 0 when `start_source` is "no focal length".
    pub sensor: Sensor,
    /// The pixel size of the start, millimetres, x and y, when it is known.
    pub pixel_mm: Option<[f64; 2]>,
    pub no_focal: Option<NoFocalReason>,
    pub notes: Vec<StartNote>,
    /// The key fields in which this sensor differs from another sensor of the same make and
    /// model: the values that split a group.
    pub split_by: Vec<String>,
    /// The sensor a user split made this one from (its label); none for a sensor of the
    /// automatic groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made_from: Option<String>,
    /// The sensor the user merged this one into: it has no images and keeps its id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merged_into: Option<SensorId>,
    /// The source of each term other than f that has a given value (metadata calibration,
    /// user); f's source is the sensor's `start_source`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub given: BTreeMap<FrameTerm, StartSource>,
    /// The image circle of the sensor, when every image shows the same one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circle: Option<SensorCircle>,
    /// Why no image circle is used although some images show one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circle_not_used: Option<String>,
}

/// What became of one file of the listing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum FileOutcome {
    /// The file is the source of this image.
    Image { image: ImageId },
    /// The same bytes as this image: reported, not added.
    Duplicate { of: ImageId },
    /// Other bytes at the path of this known image (see [`ImageOutcome::SourceChanged`]).
    Changed { image: ImageId, hash: ContentHash },
    /// A stable item error of these checked bytes and this decoder.
    Error { hash: ContentHash, code: String, detail: String, decoder: String },
    /// The bytes are of no supported image format (`code`: `image_unknown_format` or
    /// `image_format_not_read`): skipped with a warning, no item error, so the inventory stays
    /// complete (owner decision pxc-8mm). The hash and the decoder version are those of the
    /// check: a later decoder may read the file.
    NotSupported { hash: ContentHash, code: String, detail: String, decoder: String },
    /// Not read, for a reason of the listing rules.
    Excluded { reason: String },
    /// In a read batch that was skipped.
    Skipped,
}

/// One line of the report: a file of the listing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileReport {
    pub root: String,
    pub path: String,
    pub outcome: FileOutcome,
}

/// The inventory of the block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inventory {
    /// The source folders, in the order of the block (from the source map).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub roots: Vec<String>,
    /// By id.
    pub images: Vec<ImageRecord>,
    /// By id.
    pub sensors: Vec<SensorRecord>,
    /// Every file of the listing once, by root and path (from the source map).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileReport>,
    /// The files of the listing with no result (an item error, or skipped): kept in the
    /// inventory itself, so the readers that bind it know that the list is partial.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub file_gaps: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Inventory {
    /// The stored artifacts it names: the readers need the region and the thumbnail of each
    /// image (plans/fv/platform.md §3.4). The source hashes (photos, masks, videos) are no
    /// artifacts.
    pub fn names(&self) -> crate::stage::Names {
        crate::stage::Names::needs(self.images.iter().flat_map(|i| [i.region, i.content.thumbnail]))
    }

    pub fn image(&self, id: ImageId) -> Option<&ImageRecord> {
        self.images.iter().find(|i| i.id == id)
    }

    pub fn sensor(&self, id: SensorId) -> Option<&SensorRecord> {
        self.sensors.iter().find(|s| s.sensor.id == id)
    }

    /// The eligible images: the representatives that native processing uses.
    pub fn eligible(&self) -> impl Iterator<Item = &ImageRecord> {
        self.images.iter().filter(|i| i.eligible)
    }

    /// The images that a stage uses: the eligible ones that the user did not exclude. An
    /// excluded image stays in the inventory, with its features in the cache.
    pub fn used<'a>(&'a self, excluded: &'a ExcludedImages) -> impl Iterator<Item = &'a ImageRecord> {
        self.eligible().filter(|i| !excluded.contains(&i.label))
    }

    /// The inventory with no source location (the stored `inventory` payload, which the readers
    /// of the image list bind) and its source map, whose roots carry `identities` (by path).
    pub fn split(&self, identities: &BTreeMap<String, String>) -> (Inventory, SourceMap) {
        let map = SourceMap {
            // The roots of an inventory are the source folders of the block, so each has one.
            roots: self
                .roots
                .iter()
                .filter_map(|r| Some(MapRoot { path: r.clone(), identity: identities.get(r)?.clone() }))
                .collect(),
            images: self
                .images
                .iter()
                .filter(|i| !i.source.is_empty())
                .map(|i| ImageSource { image: i.id, source: i.source.clone() })
                .collect(),
            files: self.files.clone(),
            not_found: Vec::new(),
        };
        let mut core = self.clone();
        core.file_gaps = self.gaps();
        core.roots.clear();
        core.files.clear();
        for i in &mut core.images {
            i.source = SourceLocation::default();
        }
        (core, map)
    }

    /// The files of the listing with no result: an item error, or skipped.
    pub fn gaps(&self) -> u64 {
        let listed = self
            .files
            .iter()
            .filter(|f| matches!(f.outcome, FileOutcome::Error { .. } | FileOutcome::Skipped))
            .count() as u64;
        listed.max(self.file_gaps)
    }

    /// Fills in the source locations of `map`.
    pub fn join(&mut self, map: &SourceMap) {
        self.roots = map.roots.iter().map(|r| r.path.clone()).collect();
        self.files.clone_from(&map.files);
        let by_id: BTreeMap<ImageId, &SourceLocation> =
            map.images.iter().map(|s| (s.image, &s.source)).collect();
        for i in &mut self.images {
            i.source = by_id.get(&i.id).map(|s| (*s).clone()).unwrap_or_default();
        }
    }

    /// The number of eligible images that the exclusion leaves out (what a stage reports).
    pub fn left_out(&self, excluded: &ExcludedImages) -> usize {
        self.eligible().filter(|i| excluded.contains(&i.label)).count()
    }
}

/// A file of this run as the reduce gets it, in the canonical order (root, then path).
#[derive(Debug)]
pub(super) enum RunFile {
    Read { root: String, path: String, bytes: u64, result: Result<Box<ImageContent>, FileOutcome> },
    Excluded { root: String, path: String, reason: String },
    Skipped { root: String, path: String },
}

/// The file name without its last extension.
fn stem(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rsplit_once('.') {
        Some((s, _)) if !s.is_empty() => s,
        _ => name,
    }
}

/// A label that `taken` does not hold: the file name without extension, else the relative
/// path without extension, else that with `~2`, `~3`, ... (the first free).
fn image_label(path: &str, taken: &BTreeSet<String>) -> String {
    let without_ext = match path.rsplit_once('.') {
        Some((s, _)) if !s.ends_with('/') && !s.is_empty() => s,
        _ => path,
    };
    for candidate in [stem(path), without_ext] {
        if !taken.contains(candidate) {
            return candidate.to_string();
        }
    }
    (2u64..).map(|n| format!("{without_ext}~{n}")).find(|c| !taken.contains(c)).unwrap_or_default()
}

fn sensor_label(key: &SensorKey, taken: &BTreeSet<String>) -> String {
    let mut label = match (&key.make, &key.model) {
        (Some(make), Some(model)) if model.starts_with(make.as_str()) => model.clone(),
        (Some(make), Some(model)) => format!("{make} {model}"),
        (None, Some(model)) => model.clone(),
        (Some(make), None) => make.clone(),
        (None, None) => "Unknown camera".into(),
    };
    if let Some(mm) =
        key.focal_length_mm.and_then(|f| parallaxcraft_types::canonical::format_es_number(f).ok())
    {
        label.push_str(&format!(", {mm} mm"));
    }
    if !taken.contains(&label) {
        return label;
    }
    (2u64..).map(|n| format!("{label} ~{n}")).find(|c| !taken.contains(c)).unwrap_or_default()
}

/// The canonical text of a key: equal keys, and only those, give equal text.
fn key_text(key: &SensorKey) -> String {
    String::from_utf8(parallaxcraft_types::canonical::to_canonical_json(key).unwrap_or_default())
        .unwrap_or_default()
}

/// The key fields in which `a` and `b` differ.
fn differing_fields(a: &SensorKey, b: &SensorKey) -> Vec<String> {
    let (Ok(serde_json::Value::Object(a)), Ok(serde_json::Value::Object(b))) =
        (serde_json::to_value(a), serde_json::to_value(b))
    else {
        return Vec::new();
    };
    a.iter().filter(|(k, v)| b.get(*k) != Some(*v)).map(|(k, _)| k.clone()).collect()
}

/// What the C1 settings give the reduce (M1-01): the XMP switches, the sensor edits, and the
/// changed photos the user accepted.
#[derive(Clone, Debug, Default)]
pub(super) struct ReduceSettings {
    /// `xmp_calibration`: a full metadata calibration is a start (and a key value).
    pub calibration: bool,
    /// `xmp_accuracy`: the inventory keeps the position accuracy of the XMP.
    pub accuracy: bool,
    pub edits: SensorEdits,
    /// "Use the changed photos" ([`UseChanged`]): the new bytes of a changed image that the
    /// user accepted, found at its path, become its bytes.
    pub use_changed: UseChanged,
}

/// The inventory of this run. `region` gives the region artifact and the mask state of an image
/// read in this run, from its record and the image circle of its sensor; it is called after the
/// sensors are made.
pub(super) fn reduce(
    roots: &[String],
    files: Vec<RunFile>,
    previous: Option<&Inventory>,
    settings: &ReduceSettings,
    mut region: impl FnMut(&ImageRecord, Option<SensorCircle>) -> Result<(ContentHash, Option<MaskState>), String>,
) -> Result<Inventory, String> {
    let empty = Inventory::default();
    let previous = previous.unwrap_or(&empty);
    let by_hash: BTreeMap<ContentHash, &ImageRecord> =
        previous.images.iter().map(|i| (i.content.hash, i)).collect();
    let by_path: BTreeMap<(&str, &str), &ImageRecord> =
        previous.images.iter().map(|i| ((i.source.root.as_str(), i.source.path.as_str()), i)).collect();
    let mut next_id = previous.images.iter().map(|i| i.id.0).max().unwrap_or(0) + 1;
    let mut labels: BTreeSet<String> = previous.images.iter().map(|i| i.label.clone()).collect();

    // The changed images whose new bytes the user accepted, by the file that holds them exactly:
    // decided before the files, so the canonical order does not matter. Bytes that are another
    // known image (moved here) stay that image.
    let accepted: BTreeMap<(String, String), &ImageRecord> = files
        .iter()
        .filter_map(|f| match f {
            RunFile::Read { root, path, result: Ok(content), .. } => {
                let known = *by_path.get(&(root.as_str(), path.as_str()))?;
                let yes = settings.use_changed.accepted(&known.label) == Some(&content.hash)
                    && !by_hash.contains_key(&content.hash);
                yes.then(|| ((root.clone(), path.clone()), known))
            }
            _ => None,
        })
        .collect();
    let taken: BTreeSet<ImageId> = accepted.values().map(|k| k.id).collect();

    // Images of this run by hash, and the report.
    let mut claimed: BTreeMap<ContentHash, ImageId> = BTreeMap::new();
    let mut images: BTreeMap<ImageId, ImageRecord> = BTreeMap::new();
    let mut changed: BTreeMap<ImageId, ContentHash> = BTreeMap::new();
    let mut report = Vec::new();
    for file in files {
        let (root, path, outcome) = match file {
            RunFile::Excluded { root, path, reason } => (root, path, FileOutcome::Excluded { reason }),
            RunFile::Skipped { root, path } => (root, path, FileOutcome::Skipped),
            RunFile::Read { root, path, result: Err(outcome), .. } => (root, path, outcome),
            RunFile::Read { root, path, bytes, result: Ok(content) } => {
                let content = *content;
                let hash = content.hash;
                // The old bytes of an image whose new bytes were accepted are not that image.
                let known = accepted
                    .get(&(root.clone(), path.clone()))
                    .or_else(|| by_hash.get(&hash).filter(|k| !taken.contains(&k.id)))
                    .copied();
                let outcome = if let Some(of) = claimed.get(&hash) {
                    FileOutcome::Duplicate { of: *of }
                } else if let Some(known) = known {
                    // A known image, at its path or moved, or with the new bytes the user
                    // accepted: it keeps its id and label, and is used again (an earlier run
                    // may have marked it not listed or changed).
                    let mut record = known.clone();
                    record.physical = format!("content:{hash}");
                    record.source = SourceLocation { root: root.clone(), path: path.clone() };
                    record.bytes = bytes;
                    record.content = content;
                    record.mask = None;
                    record.outcome = ImageOutcome::Ok;
                    record.eligible = true;
                    record.representative = Some(record.id);
                    claimed.insert(hash, record.id);
                    let id = record.id;
                    images.insert(id, record);
                    FileOutcome::Image { image: id }
                } else if let Some(known) = by_path.get(&(root.as_str(), path.as_str())) {
                    changed.insert(known.id, hash);
                    FileOutcome::Changed { image: known.id, hash }
                } else {
                    let id = ImageId(next_id);
                    next_id += 1;
                    let label = image_label(&path, &labels);
                    labels.insert(label.clone());
                    claimed.insert(hash, id);
                    images.insert(
                        id,
                        ImageRecord {
                            id,
                            physical: format!("content:{hash}"),
                            source: SourceLocation { root: root.clone(), path: path.clone() },
                            bytes,
                            frame: None,
                            label,
                            sensor: SensorId(0),
                            // Set below, when the sensors are made.
                            region: hash,
                            eligible: true,
                            representative: Some(id),
                            outcome: ImageOutcome::Ok,
                            content,
                            mask: None,
                        },
                    );
                    FileOutcome::Image { image: id }
                };
                (root, path, outcome)
            }
        };
        report.push(FileReport { root, path, outcome });
    }
    // Known images not found again keep their record, not eligible.
    for known in &previous.images {
        if images.contains_key(&known.id) {
            continue;
        }
        let mut record = known.clone();
        record.outcome = match changed.get(&known.id) {
            Some(now) => ImageOutcome::SourceChanged { now: *now },
            None => ImageOutcome::NotListed,
        };
        record.eligible = false;
        record.representative = None;
        images.insert(record.id, record);
    }

    let mut sensors = make_sensors(previous, &mut images, settings);
    sensors.sort_by_key(|s| s.sensor.id);
    // The regions of the images read in this run: the mask and the circle of the sensor.
    let circles: BTreeMap<SensorId, SensorCircle> =
        sensors.iter().filter_map(|s| s.circle.map(|c| (s.sensor.id, c))).collect();
    for record in images.values_mut().filter(|r| r.outcome == ImageOutcome::Ok) {
        (record.region, record.mask) = region(record, circles.get(&record.sensor).copied())?;
    }
    Ok(Inventory {
        roots: roots.to_vec(),
        images: images.into_values().collect(),
        sensors,
        files: report,
        file_gaps: 0,
    })
}

/// The sensor key of an image record, from the metadata as the inventory keeps it.
pub(super) fn record_key(record: &ImageRecord) -> SensorKey {
    sensor_key(&record.content.metadata, record.content.layout())
}

/// A sensor while the reduce makes it: its record, and the image whose metadata gives its start
/// (the first image of its automatic key, by id).
struct Making {
    record: SensorRecord,
    start_from: Option<ImageId>,
}

/// A new sensor record with no start yet.
fn new_sensor(id: SensorId, label: String, key: SensorKey) -> SensorRecord {
    SensorRecord {
        sensor: Sensor {
            id,
            label,
            model: CameraModelKind::Frame,
            medium: CaptureMedium::Unknown,
            key,
            terms: Default::default(),
            term_states: Default::default(),
            start_source: StartSource::NoFocalLength,
        },
        pixel_mm: None,
        no_focal: None,
        notes: Vec::new(),
        split_by: Vec::new(),
        made_from: None,
        merged_into: None,
        given: BTreeMap::new(),
        circle: None,
        circle_not_used: None,
    }
}

/// The sensors of the inventory and the sensor of each image (sparse §5.1 "Sensor groups",
/// "Start values", "Edit sensor groups"):
///
/// - **Automatic groups.** A known key keeps its sensor (id and label); a new key gets the next
///   sensor id, in the order of its first image id.
/// - **Made sensors** (a user split): a known label keeps its id, a new one gets the next id. It
///   has the key and the start of the sensor it was made from, never an adjusted calibration.
/// - **Images.** An assigned image goes to its sensor, else to its automatic one; then through
///   the merges to the sensor it was merged into. A merged sensor keeps its record, with no
///   images, and the target keeps its own start and term states.
/// - **Starts.** Each sensor with images of this run gets its start again by the precedence of
///   [`resolve`], with its user setup; a sensor with none keeps its record.
/// - **Image circle.** One circle per sensor, used only when every image of the sensor shows
///   one and they agree within [`CIRCLE_AGREEMENT`] of the radius (plus 2 px).
fn make_sensors(
    previous: &Inventory,
    images: &mut BTreeMap<ImageId, ImageRecord>,
    settings: &ReduceSettings,
) -> Vec<SensorRecord> {
    let edits = &settings.edits;
    // The XMP switches act on the metadata that the inventory keeps.
    for record in images.values_mut() {
        if !settings.calibration {
            record.content.metadata.calibration = None;
        }
        if !settings.accuracy {
            record.content.metadata.accuracy = None;
        }
    }
    let mut by_label: BTreeMap<String, Making> = previous
        .sensors
        .iter()
        .map(|s| (s.sensor.label.clone(), Making { record: s.clone(), start_from: None }))
        .collect();
    let mut auto: BTreeMap<String, String> = previous
        .sensors
        .iter()
        .filter(|s| s.made_from.is_none())
        .map(|s| (key_text(&s.sensor.key), s.sensor.label.clone()))
        .collect();
    let mut taken: BTreeSet<String> = by_label.keys().cloned().collect();
    let mut next = previous.sensors.iter().map(|s| s.sensor.id.0).max().unwrap_or(0) + 1;
    let mut auto_of: BTreeMap<ImageId, String> = BTreeMap::new();
    for record in images.values() {
        let key = record_key(record);
        let label = auto.entry(key_text(&key)).or_insert_with(|| {
            let label = sensor_label(&key, &taken);
            taken.insert(label.clone());
            by_label.insert(
                label.clone(),
                Making { record: new_sensor(SensorId(next), label.clone(), key), start_from: None },
            );
            next += 1;
            label
        });
        if let Some(m) = by_label.get_mut(label.as_str()) {
            m.start_from = m.start_from.or(Some(record.id));
        }
        auto_of.insert(record.id, label.clone());
    }
    // Made sensors, sources first (a made sensor can be the source of another).
    let mut pending: Vec<(&String, &String)> = edits.made.iter().collect();
    let mut done: BTreeSet<&String> = BTreeSet::new();
    while !pending.is_empty() {
        let before = pending.len();
        pending.retain(|&(label, from)| {
            let waits = edits.made.contains_key(from) && !done.contains(from);
            let Some(source) = by_label.get(from.as_str()).filter(|_| !waits) else { return true };
            let (key, start_from) = (source.record.sensor.key.clone(), source.start_from);
            let making = by_label.entry(label.clone()).or_insert_with(|| {
                let m = Making {
                    record: new_sensor(SensorId(next), label.clone(), key.clone()),
                    start_from: None,
                };
                next += 1;
                m
            });
            making.record.sensor.key = key;
            making.record.made_from = Some(from.clone());
            making.start_from = start_from;
            done.insert(label);
            false
        });
        if pending.len() == before {
            break;
        }
    }
    // The sensor of each image.
    let ids: BTreeMap<String, SensorId> =
        by_label.iter().map(|(l, m)| (l.clone(), m.record.sensor.id)).collect();
    for record in images.values_mut() {
        let auto_label = auto_of.get(&record.id).cloned().unwrap_or_default();
        let assigned = edits.assigned.get(&record.label).filter(|s| ids.contains_key(s.as_str()));
        let label = assigned.cloned().unwrap_or(auto_label);
        let label = edits.resolve(&label).filter(|t| ids.contains_key(*t)).unwrap_or(&label).to_string();
        record.sensor = ids.get(&label).copied().unwrap_or(SensorId(0));
    }
    for (label, m) in &mut by_label {
        m.record.merged_into = edits
            .merged
            .contains_key(label)
            .then(|| edits.resolve(label).and_then(|t| ids.get(t).copied()))
            .flatten();
    }
    // Starts, models and circles of the sensors with images of this run.
    let mut members: BTreeMap<SensorId, Vec<&ImageRecord>> = BTreeMap::new();
    for record in images.values() {
        members.entry(record.sensor).or_default().push(record);
    }
    let mut out = Vec::new();
    for (label, m) in by_label {
        let Making { mut record, start_from } = m;
        let members = members.get(&record.sensor.id).map(Vec::as_slice).unwrap_or(&[]);
        if let Some(first) = start_from.and_then(|id| images.get(&id)) {
            let setup = edits.setup.get(&label);
            let start = resolve(&first.content.metadata, first.content.layout(), setup, settings.calibration);
            record.sensor.model = setup.and_then(|s| s.model).unwrap_or(CameraModelKind::Frame);
            record.sensor.terms = start.terms;
            record.sensor.term_states = start.term_states;
            record.sensor.start_source = start.source;
            record.pixel_mm = start.pixel_mm;
            record.no_focal = start.no_focal;
            record.notes = start.notes;
            record.given = start.given;
        }
        if !members.is_empty() {
            (record.circle, record.circle_not_used) = sensor_circle(members);
        }
        out.push(record);
    }
    let keys: Vec<(SensorId, SensorKey)> =
        out.iter().filter(|s| s.merged_into.is_none()).map(|s| (s.sensor.id, s.sensor.key.clone())).collect();
    for s in &mut out {
        let mut split: BTreeSet<String> = BTreeSet::new();
        for (_, other) in keys.iter().filter(|(id, k)| {
            *id != s.sensor.id
                && *k != s.sensor.key
                && k.make == s.sensor.key.make
                && k.model == s.sensor.key.model
        }) {
            split.extend(differing_fields(&s.sensor.key, other));
        }
        s.split_by = split.into_iter().collect();
    }
    out
}

/// The share of the radius within which the image circles of one sensor agree.
pub const CIRCLE_AGREEMENT: f64 = 0.01;

/// The image circle of a sensor from the circles its images show: the median centre and
/// radius, when every image shows one and each is within [`CIRCLE_AGREEMENT`] of the radius
/// (plus 2 px) of the median; else none, with the reason when some image shows one.
fn sensor_circle(members: &[&ImageRecord]) -> (Option<SensorCircle>, Option<String>) {
    let shown: Vec<CircleEvidence> = members.iter().filter_map(|r| r.content.circle).collect();
    if shown.is_empty() {
        return (None, None);
    }
    if shown.len() < members.len() {
        let n = members.len() - shown.len();
        return (None, Some(format!("{n} of {} images show no sharp image circle", members.len())));
    }
    let median = |f: &dyn Fn(&CircleEvidence) -> f64| {
        let mut v: Vec<f64> = shown.iter().map(f).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let c = SensorCircle {
        centre: [median(&|e| e.centre[0]), median(&|e| e.centre[1])],
        radius: median(&|e| e.radius),
    };
    let tolerance = CIRCLE_AGREEMENT * c.radius + 2.0;
    let apart = shown
        .iter()
        .filter(|e| {
            (e.centre[0] - c.centre[0]).hypot(e.centre[1] - c.centre[1]) > tolerance
                || (e.radius - c.radius).abs() > tolerance
        })
        .count();
    if apart > 0 {
        return (None, Some(format!("the image circles of {apart} images differ from the others")));
    }
    (Some(c), None)
}

/// The product checks of the inventory (plans/fv/sparse.md §5, "Product checks"): stable
/// unique ids, unique labels, a sensor for each image, decoded sizes, the region and
/// representative rules, and the listing reported once per file.
pub(super) fn check(inventory: &Inventory, listed: &BTreeSet<(String, String)>) -> Result<(), String> {
    let mut ids = BTreeSet::new();
    let mut labels = BTreeSet::new();
    for i in &inventory.images {
        if i.id.0 == 0 || !ids.insert(i.id) {
            return Err(format!("image id {} is zero or not unique", i.id));
        }
        if !labels.insert(i.label.as_str()) {
            return Err(format!("the label {} is not unique", i.label));
        }
        let Some(sensor) = inventory.sensor(i.sensor) else {
            return Err(format!("image {} names no sensor of the inventory", i.id));
        };
        // One calibration holds images of one size, and a merged sensor holds none.
        let key = &sensor.sensor.key;
        if i.outcome == ImageOutcome::Ok
            && ((key.width, key.height) != (i.content.width, i.content.height)
                || sensor.merged_into.is_some())
        {
            return Err(format!(
                "image {} is on the sensor {}, which cannot hold it",
                i.id, sensor.sensor.id
            ));
        }
        if i.content.width == 0 || i.content.height == 0 {
            return Err(format!("image {} has no decoded size", i.id));
        }
        if i.eligible != (i.representative == Some(i.id)) || (i.eligible && i.outcome != ImageOutcome::Ok) {
            return Err(format!("image {} breaks the representative rule", i.id));
        }
    }
    let reported: Vec<(String, String)> =
        inventory.files.iter().map(|f| (f.root.clone(), f.path.clone())).collect();
    let unique: BTreeSet<(String, String)> = reported.iter().cloned().collect();
    if unique.len() != reported.len() || unique != *listed {
        return Err("the report does not list every file of the listing exactly once".into());
    }
    let mut sensor_ids = BTreeSet::new();
    for s in &inventory.sensors {
        if !sensor_ids.insert(s.sensor.id) {
            return Err(format!("sensor id {} is not unique", s.sensor.id));
        }
        let f = s.sensor.terms.f;
        let no_focal = s.sensor.start_source == parallaxcraft_types::sensor::StartSource::NoFocalLength;
        if no_focal != (f == 0.0) || !(f.is_finite() && f >= 0.0) {
            return Err(format!(
                "sensor {} has a start f of {f} with source {:?}",
                s.sensor.id, s.sensor.start_source
            ));
        }
    }
    Ok(())
}
