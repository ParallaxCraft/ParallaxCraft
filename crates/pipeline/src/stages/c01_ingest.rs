//! C1 ingest (MVP-C1; plans/fv/sparse.md §5.1 "Ingest", "Sensor groups", "Start values";
//! plans/fv/jobs.md §4.4 "Ingest is the start of the computation", §4.5 "Jobs pin source
//! bytes"; plans/plan.md §3.4 "Source images stay where they are"). Source folders become the
//! inventory of the block: image records with their persistent ids, labels, sensors with start
//! values, thumbnails, and one report line for each file. Photos stay where they are (D14.11);
//! their identity is the content hash. The sharpness of the photos is measured by the optional
//! image quality step ([`super::c01q_image_quality`]).
//!
//! # Tasks
//!
//! 1. `c01.list` (plan, required): lists each source root again (a listing is never a cache
//!    hit), iteratively, with [`MAX_DEPTH`] and [`MAX_ENTRIES`]. A walk at a limit ends with
//!    the typed error `walk_limit`: no listing, no batch, never a smaller image set. A folder
//!    or file that cannot be listed is a source failure, never an empty folder. With a file
//!    list for a root (`images.add` with files), only those files are listed. Not read, each
//!    with its reason in the listing:
//!    - `hidden`: a name (of the file or of a folder on its path) that starts with `.`, so
//!      also the `._*` files of macOS;
//!    - `system_file`: `thumbs.db`, `desktop.ini` (case ignored);
//!    - `link_not_followed`: a symbolic link (to a folder or a file): so a folder loop cannot
//!      occur and no path leaves the root (the walk uses `cap-std`, never a string test);
//!    - `project_storage`: the data folder of a ParallaxCraft project (`<name>.files` with the
//!      head file `<name>.pxc` beside it, or with its copy `project/head.toml` inside, a head file
//!      by its content), not walked;
//!    - `not_a_file`: a pipe, socket, or device;
//!    - `not_an_image_name`: an extension that is no image format of the plan ([`IMAGE_EXTENSIONS`]);
//!    - `name_not_utf8`.
//!
//!    The exclusion of files that the project published as exports (path and hash) comes with
//!    the first export inside a source folder (MVP-C13).
//! 2. `c01.read` (map, skippable): batches of [`BATCH`] listed files. Each file is read whole
//!    and hashed by the bounded source reader first; then the format comes from the content,
//!    the size from the frame header, the metadata from Exif, and the thumbnail and the image
//!    circle from a reduced decode ([`parallaxcraft_image::decode_level`], pxc-g0zu): no photo
//!    is decoded at full size, so no decoded frame is kept for later stages. Split by cause (owner
//!    decision pxc-8mm): bytes of no supported image format (a PNG while there is no PNG
//!    decoder, a text file with an image name) give the warning outcome `NotSupported`, with the
//!    reason, the checked hash and the decoder version: a valid result, so the inventory stays
//!    complete. A supported format that fails to decode (a corrupt JPEG) is a stable item error
//!    with the checked hash and the decoder version, an item outcome of the committed batch,
//!    never a task error. A file that cannot be read is never an item error.
//!    Reuse: when the inventory before this run has an image with the same hash, decoder, and
//!    kernel version, its content is taken after the read (a content key: hash and decoder
//!    inputs, no path), so a second ingest reads and hashes every file again and decodes
//!    nothing; only the metadata is read again from the bytes.
//!    The thumbnails that the task makes are packed in its item manifest (plans/fv/platform.md
//!    §3.4 "Pack files"): one publication a task, not one a photo (pxc-nqob). Each keeps its
//!    own name; a thumbnail taken from the inventory before stays in the pack that holds it.
//! 3. `c01.index` (reduce, required): the inventory ([`inventory`]): one record for each
//!    physical image in the canonical order (root order of the block, then path bytes), with
//!    the records of the inventory before kept by content hash.
//!
//! # References (plans/fv/platform.md §3.4)
//!
//! Each JSON output declares the stored artifacts it names: a read manifest needs its thumbnails,
//! a mask output and a region their valid pixels, the inventory the region and thumbnail of each
//! image. Source hashes (photos, masks) are no artifacts and are not references.
//!
//! # Rules where the plan leaves a choice (MVP-C1)
//!
//! - **Ids.** A new image gets the next persistent id after the highest of the inventory
//!   before, in the canonical order; a known content hash keeps its id, label, and sensor, also
//!   at a new path (the location is updated). Sensors: a known key keeps its sensor; a new key
//!   gets the next sensor id, in the order of its first image id.
//! - **Physical image.** `content:<hash>` for a photo. A second file with the same bytes is a
//!   duplicate: reported with the image it repeats (the first in the canonical order, or the
//!   known one), not added. So in the MVP each record is its own representative while it is
//!   eligible.
//! - **Labels.** The file name without its extension; when that is taken, the relative path
//!   without the extension; then a suffix `~2`, `~3`. Labels are unique across folders and
//!   never change after the first ingest.
//! - **Second ingest.** Other bytes at the path of a known image: the record keeps its bytes
//!   and identity, is not eligible, and is reported (`source_changed`); the new bytes are not
//!   added as a new image. A known image whose bytes are not found: kept, not eligible
//!   (`not_listed`). Both make the inventory partial. A known image whose bytes are found again
//!   (by their hash, at any path) is used again.
//! - **Use the changed photos** ([`parallaxcraft_types::UseChanged`], the saved setting
//!   `images.use_changed`): the bytes that the user accepted for a changed image, found at its
//!   path, become its bytes; it keeps its id, label and sensor rules. Other bytes there stay
//!   `source_changed`, and its old bytes found elsewhere are not that image any more.
//! - **Usable source region.** Its own artifact for each image (`c01.region`, [`UsableRegion`]):
//!   the whole image, minus the mask of the block's mask import, minus the area outside the
//!   image circle of its sensor (M1-01). A change of a mask, of a sensor group, or of the
//!   image circle makes a new region with no new decode.
//!
//! # Masks (M1-01)
//!
//! With a mask import ([`parallaxcraft_types::MaskImport`], the saved setting
//! `images.masks`), a `c01.mask` task (map, skippable) after each read task reads the mask
//! file of each image of its batch ([`parallaxcraft_image::mask`], the rules of
//! plans/fv/formats.md §7.5 row "Masks") and stores its valid pixels; the index makes the regions.
//! An image with no mask file has none (reported); a refused mask (size, swapped size, layout)
//! is reported and makes the inventory partial (`mask_refused`).
//!
//! # Sensor edits and starts (M1-01)
//!
//! The index applies the sensor edits of the block ([`parallaxcraft_types::SensorEdits`],
//! `images.sensor_edits`: split, merge, assign, and the user setup of a sensor) and the start
//! precedence of [`parallaxcraft_meta::start::resolve`]; the step parameters
//! `xmp_calibration` and `xmp_accuracy` say whether a metadata calibration is a start and
//! whether the XMP position accuracy is kept ([`edits`] checks an edit against the inventory).
//! - **Status.** Item errors, skipped batches, changed and missing sources make the inventory
//!   partial; a file of no supported format (a warning) does not (pxc-8mm). A listing with no eligible image is a
//!   valid inventory with the limit `no_eligible_images` (plans/fv/sparse.md §5).
//! - **Decode limits.** [`DECODE_LIMITS`]: a larger image is the item error `image_too_large`.
//!
//! The sensor key and the start rules (1) and (2) are in `parallaxcraft-meta` ([`sensor_key`],
//! [`start_values`]); the thumbnail and the image circle in `parallaxcraft-image`.
//!
//! [`sensor_key`]: parallaxcraft_meta::sensor_key
//! [`start_values`]: parallaxcraft_meta::start::start_values

pub mod edits;
mod inventory;

use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use cap_std::fs::Dir;
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_image::{DECODER_VERSION, DecodeLimits, DecodeProfile, circle, review};
use parallaxcraft_store::source::{SourceError, read_source};
use parallaxcraft_store::{READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, Resources, SolutionStatus};
use serde::{Deserialize, Serialize};

use self::inventory::RunFile;
pub use self::inventory::{
    CIRCLE_AGREEMENT, FileOutcome, FileReport, ImageContent, ImageOutcome, ImageRecord, ImageSource,
    Inventory, MapRoot, MaskState, SensorCircle, SensorRecord, SourceLocation, SourceMap, VideoFrame,
};
use crate::info::C01 as INFO;
use crate::stage::{
    Assembled, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage, get_json,
    put_json, put_json_packed,
};
use crate::task::{KindInfo, STAT_WORK_PHOTOS, STAT_WORK_PIXELS, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// Files per read task (plans/fv/jobs.md §4.4).
pub const BATCH: usize = 64;
/// The walk limits.
pub const MAX_DEPTH: usize = 32;
pub const MAX_ENTRIES: usize = 200_000;
/// The largest source file that ingest reads.
pub const MAX_FILE_BYTES: u64 = 1 << 30;
/// The decode limits of ingest: 2^28 pixels (268 MP) and 4 GiB of decoder memory.
pub const DECODE_LIMITS: DecodeLimits = DecodeLimits { max_pixels: 1 << 28, max_bytes: 4 << 30 };
pub use crate::info::IMAGE_EXTENSIONS;
/// System files that are never images (case ignored).
pub const SYSTEM_FILES: &[&str] = &["thumbs.db", "desktop.ini"];
/// The largest head file that the walk reads to find a project folder.
const HEAD_FILE_BYTES: u64 = 1 << 16;

const LISTING_KIND: &str = "c01.listing";
const ITEMS_KIND: &str = "c01.items";
const MASKS_KIND: &str = "c01.masks";
/// The largest mask file that ingest reads.
pub const MAX_MASK_BYTES: u64 = 1 << 30;
/// The container kind of a usable source region ([`UsableRegion`]).
pub const REGION_KIND: &str = "c01.region";
const INVENTORY_KIND: &str = "c01.inventory";
/// The container kind of the source map ([`SourceMap`]).
pub const SOURCES_KIND: &str = "c01.sources";
/// The payload role of the inventory in the product: with no source location, so a relink to
/// the same bytes keeps it (the readers of the image list bind it, [`Ingest::read_key`]).
pub const INVENTORY_ROLE: &str = "inventory";
/// The payload role of the source map in the product.
pub const SOURCES_ROLE: &str = "sources";

/// The listing of one root.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Listing {
    pub root: String,
    /// Relative paths with `/`, sorted by bytes.
    pub files: Vec<String>,
    /// The size of each file of `files`, in the same order: what the plan sizes the read tasks by.
    pub sizes: Vec<ListedFile>,
    pub excluded: Vec<Excluded>,
}

/// The size of a listed file: its bytes, and the decode profile of its headers when they are
/// those of a JPEG that this decoder reads (plans/fv/formats.md §7.5: the task memory estimate
/// uses it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListedFile {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<DecodeProfile>,
}

/// The most bytes of a file that the listing reads to find its first scan header.
const HEADER_BYTES: u64 = 16 << 20;

/// The size of the file `path` of `dir`: its first bytes, more of them until the first scan
/// header shows. A file that cannot be read gets no size here: its read task reports it.
fn listed_file(read: &(dyn Fn(u64) + Sync), dir: &Dir, path: &str) -> ListedFile {
    let mut prefix = 64 << 10;
    loop {
        let Ok((bytes, len)) =
            parallaxcraft_store::source::read_prefix(dir, Path::new(path), MAX_FILE_BYTES, prefix)
        else {
            return ListedFile::default();
        };
        read(bytes.len() as u64);
        match parallaxcraft_image::decode_profile(&bytes) {
            Ok(Some(profile)) => return ListedFile { bytes: len, profile: Some(profile) },
            Ok(None) if (bytes.len() as u64) < len && prefix < HEADER_BYTES => {
                prefix = (prefix * 8).min(HEADER_BYTES)
            }
            _ => return ListedFile { bytes: len, profile: None },
        }
    }
}

/// What a task that reads photos holds besides them: the runner's resident memory from earlier
/// tasks (a pipeline run's task peak counts it) and the allocator's slack.
pub const PHOTO_TASK_BASE: u64 = 512 << 20;

/// The metadata, the thumbnail and its encoding of one photo, at most.
const FILE_SLACK: u64 = 16 << 20;

/// The memory of one file of a read task at its peak: its bytes and the reduced decode of its
/// thumbnail, or that decode's output and the decode of its image circle.
fn read_peak(file: &ListedFile) -> u64 {
    let decode = file.profile.map_or(0, |p| {
        let thumb = review::thumbnail_level(p.width, p.height);
        let circle = circle::work_level(p.width, p.height);
        p.peak(thumb).max(p.output(thumb) + p.peak(circle))
    });
    file.bytes + decode + FILE_SLACK
}

/// The threads and the memory of a read task of `files` on a node of `budget`: as many files
/// side by side as the node's CPU slots and its memory (less an eighth) leave room for, at least
/// one; the memory of the largest of them at once.
fn read_size(files: &[ListedFile], budget: &Resources) -> (u32, u64) {
    let mut peaks: Vec<u64> = files.iter().map(read_peak).collect();
    peaks.sort_unstable_by(|a, b| b.cmp(a));
    let room = (budget.memory - budget.memory / 8).saturating_sub(PHOTO_TASK_BASE);
    let mut threads = 0usize;
    let mut held = 0u64;
    for p in peaks.iter().take(budget.cpu.max(1) as usize) {
        if threads > 0 && held + p > room {
            break;
        }
        held += p;
        threads += 1;
    }
    (threads.max(1) as u32, PHOTO_TASK_BASE + held)
}

/// The parameters of a read task's size: its threads and its memory (the index task's too).
const THREADS_PARAM: &str = "threads";
const MEMORY_PARAM: &str = "memory";

/// What the index task holds besides the files' records: the runner's resident memory from
/// earlier tasks. Its measured peaks reach 0.52 GiB, with 28 photos and with 415 (pxc-f8uz).
const INDEX_BASE: u64 = 640 << 20;

/// What the index holds of one listed file: its listing entry, its item of a read manifest,
/// its record of the inventory (and of the one before) and their JSON.
const INDEX_FILE_BYTES: u64 = 32 << 10;

/// The memory of the index of these listings: the base and each file's records; with masks,
/// the two bits per pixel of the one valid mask in work too.
fn index_memory(listings: &[Listing], masks: bool) -> u64 {
    let files: u64 = listings.iter().map(|l| (l.files.len() + l.excluded.len()) as u64).sum();
    let mask = if masks { 64 << 20 } else { 0 };
    INDEX_BASE + files * INDEX_FILE_BYTES + mask
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Excluded {
    pub path: String,
    pub reason: String,
}

/// The result of one listed file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    root: String,
    path: String,
    #[serde(with = "parallaxcraft_types::u64_text")]
    bytes: u64,
    result: ItemResult,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case", deny_unknown_fields)]
enum ItemResult {
    Image(Box<ImageContent>),
    /// A stable item error of these checked bytes and this decoder.
    Error {
        hash: ContentHash,
        code: String,
        detail: String,
        decoder: String,
    },
    /// Bytes of no supported image format: a valid result with a warning, not an item error.
    NotSupported {
        hash: ContentHash,
        code: String,
        detail: String,
        decoder: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ItemManifest {
    items: Vec<Item>,
}

/// The usable source region of an image. The whole image is `whole_image` with no other field
/// (the bytes of the MVP, so the region keys of earlier features stay).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsableRegion {
    pub width: u32,
    pub height: u32,
    /// `whole_image`, or `masked`: only the pixels of `valid`.
    pub region: String,
    /// The valid pixels (a [`parallaxcraft_image::mask::ValidMask`] artifact): the mask and the
    /// image circle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid: Option<ContentHash>,
    /// The source hash of the mask file that acts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<ContentHash>,
    /// The image circle of the sensor that acts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circle: Option<SensorCircle>,
}

/// The mask of one image as a `c01.mask` task found it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaskItem {
    root: String,
    path: String,
    /// The mask file, relative to the mask folder.
    file: String,
    result: MaskResult,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case", deny_unknown_fields)]
enum MaskResult {
    /// The valid pixels of the mask (artifact), its source hash, and the excluded count.
    Mask {
        hash: ContentHash,
        valid: ContentHash,
        #[serde(with = "parallaxcraft_types::u64_text")]
        excluded: u64,
    },
    NoFile,
    Refused {
        code: String,
        detail: String,
    },
}

/// Reads the inventory of a published `image_list` product, with the source locations of its
/// source map; or a stored inventory payload (which has none, or, in a product of version 3 and
/// before, its own).
pub fn read_inventory(
    store: &dyn parallaxcraft_store::ArtifactStore,
    product: &ContentHash,
) -> Result<Inventory, TaskFailure> {
    let Some(content) = product_content(store, product)? else {
        return get_json(store, product, INVENTORY_KIND);
    };
    let mut inventory: Inventory =
        get_json(store, &payload(&content, product, INVENTORY_ROLE)?, INVENTORY_KIND)?;
    if let Some(map) = content.payloads.iter().find(|p| p.role == SOURCES_ROLE) {
        let map: SourceMap = get_json(store, &map.hash, SOURCES_KIND)?;
        inventory.join(&map);
    }
    Ok(inventory)
}

/// Whether an image list is partial: known images not found or changed, or files with no
/// result. It follows from the inventory alone, as [`image_list_limits`] does.
pub fn image_list_partial(inventory: &Inventory) -> bool {
    inventory.gaps() > 0
        || inventory
            .images
            .iter()
            .any(|i| matches!(i.outcome, ImageOutcome::SourceChanged { .. } | ImageOutcome::NotListed))
}

/// The limits of an image list: they follow from its inventory alone (the image outcomes), so a
/// reader that binds the inventory payload ([`inventory_key`]) gives the same ones.
pub fn image_list_limits(inventory: &Inventory) -> Vec<Limit> {
    let state = |s: fn(&ImageOutcome) -> bool| inventory.images.iter().filter(|i| s(&i.outcome)).count();
    let changed = state(|o| matches!(o, ImageOutcome::SourceChanged { .. }));
    let not_listed = state(|o| matches!(o, ImageOutcome::NotListed));
    let eligible = inventory.eligible().count();
    let mask_refused =
        inventory.eligible().filter(|i| matches!(i.mask, Some(MaskState::Refused { .. }))).count();
    let mut limits = Vec::new();
    for (code, n, what) in [
        ("source_changed", changed, "known images have other bytes at their path"),
        ("not_listed", not_listed, "known images were not found in the source folders"),
        ("no_eligible_images", usize::from(eligible == 0), "no image of the listing can be used"),
        (
            "mask_refused",
            mask_refused,
            "images have a mask file that is refused or was not read; they have no mask",
        ),
    ] {
        if n > 0 {
            limits.push(Limit { code: code.into(), detail: format!("{n}: {what}") });
        }
    }
    limits
}

/// The source map of a published `image_list` product: its `sources` payload, or for a product
/// of version 3 and before the locations its inventory holds.
pub fn read_source_map(
    store: &dyn parallaxcraft_store::ArtifactStore,
    product: &ContentHash,
) -> Result<SourceMap, TaskFailure> {
    if let Some(content) = product_content(store, product)?
        && let Some(map) = content.payloads.iter().find(|p| p.role == SOURCES_ROLE)
    {
        return get_json(store, &map.hash, SOURCES_KIND);
    }
    let inventory = read_inventory(store, product)?;
    Ok(inventory.split(&BTreeMap::new()).1)
}

/// The hash that the readers of an `image_list` product bind: its inventory payload, which
/// holds no source location.
pub fn inventory_key(
    store: &dyn parallaxcraft_store::ArtifactStore,
    product: &ContentHash,
) -> Result<ContentHash, TaskFailure> {
    match product_content(store, product)? {
        Some(content) => payload(&content, product, INVENTORY_ROLE),
        None => Ok(*product),
    }
}

/// The product content of `name`, or `None` when it is not a product header.
fn product_content(
    store: &dyn parallaxcraft_store::ArtifactStore,
    name: &ContentHash,
) -> Result<Option<ProductContent>, TaskFailure> {
    let head = store.head(name, &READ_BUDGET)?;
    if head.kind() != parallaxcraft_artifact::product::PRODUCT_HEADER_KIND {
        return Ok(None);
    }
    let bytes = store.get(name, &READ_BUDGET)?;
    ProductContent::decode(name, &bytes)
        .map(Some)
        .map_err(|e| TaskFailure::Error { code: "wrong_input".into(), detail: e.to_string() })
}

fn payload(content: &ProductContent, product: &ContentHash, role: &str) -> Result<ContentHash, TaskFailure> {
    content.payloads.iter().find(|p| p.role == role).map(|p| p.hash).ok_or_else(|| TaskFailure::Error {
        code: "wrong_input".into(),
        detail: format!("{product} has no {role} payload"),
    })
}

/// Writes a new `image_list` product: `old` with the source map `map` in place of its own
/// (relink, D14.11). Its inventory payload, and so every key of its readers, stays.
pub fn with_source_map(
    store: &dyn parallaxcraft_store::ArtifactStore,
    scope: &TempScope,
    old: &ContentHash,
    map: &SourceMap,
) -> Result<ContentHash, TaskFailure> {
    let Some(mut content) = product_content(store, old)? else {
        return Err(TaskFailure::Error {
            code: "wrong_input".into(),
            detail: format!("{old} is no product"),
        });
    };
    let inventory = payload(&content, old, INVENTORY_ROLE)?;
    let core: Inventory = get_json(store, &inventory, INVENTORY_KIND)?;
    // A product of version 3 holds its locations in the inventory: the new one is split.
    let inventory = if core.images.iter().any(|i| !i.source.is_empty()) || !core.files.is_empty() {
        {
            let core = core.split(&BTreeMap::new()).0;
            put_json(store, scope, INVENTORY_KIND, &core, &core.names())?
        }
    } else {
        inventory
    };
    let map = put_json(store, scope, SOURCES_KIND, map, &Names::NONE)?;
    content.payloads = vec![
        RoleHash { role: INVENTORY_ROLE.into(), hash: inventory },
        RoleHash { role: SOURCES_ROLE.into(), hash: map },
    ];
    content.product_version = PRODUCT_VERSION;
    content.normalise();
    let (_, bytes) = content
        .encode()
        .map_err(|e| TaskFailure::Error { code: "wrong_input".into(), detail: e.to_string() })?;
    Ok(store.put(scope, &bytes, NameRule::Container)?.name)
}

/// The version of the `image_list` product: 5 holds no sharpness (the image quality step has it).
const PRODUCT_VERSION: u32 = 5;

#[derive(Debug)]
struct List;
#[derive(Debug)]
struct Read;
#[derive(Debug)]
struct Index;
#[derive(Debug)]
struct Mask;

static LIST: List = List;
static READ: Read = Read;
static INDEX: Index = Index;
static MASK: Mask = Mask;
static KINDS: [&dyn TaskKind; 4] = [&LIST, &READ, &INDEX, &MASK];

/// The probe of each source root before the listing (plans/fv/platform.md §3.4 "Relink"): a
/// root whose path names another folder now, or whose identity cannot be confirmed, gives no
/// access; one that cannot be reached is a wait for storage. Both pause the job with the
/// reason, and nothing is listed.
fn probe_roots(sources: &[crate::stage::SourceRoot]) -> Result<(), StageError> {
    use parallaxcraft_store::source::{RootProbe, parse_identity, probe_root};
    for s in sources {
        let stored = parse_identity(&s.identity).ok_or_else(|| {
            StageError::Invalid(format!("the stored identity of the source folder {} is damaged", s.root))
        })?;
        match probe_root(Path::new(&s.root), &stored) {
            RootProbe::Reached(_) => {}
            RootProbe::NotReachable(why) => {
                return Err(StageError::Unavailable(format!("waiting for storage: {why}")));
            }
            RootProbe::Refused(why) => return Err(StageError::Unavailable(why)),
        }
    }
    Ok(())
}

fn walk_limit(detail: String) -> TaskFailure {
    TaskFailure::Error { code: "walk_limit".into(), detail }
}

/// Whether the folder `name` in `folder` (relative, with a trailing `/`, or empty) of `dir` is
/// the data folder of a project: `<stem>.files` with a head file beside it or its copy inside.
fn is_project(dir: &Dir, folder: &str, name: &str) -> bool {
    use parallaxcraft_project::layout::{DATA_FOLDER_EXTENSION, HEAD_COPY, HEAD_FILE_EXTENSION};
    let Some(stem) = name.strip_suffix(DATA_FOLDER_EXTENSION).and_then(|n| n.strip_suffix('.')) else {
        return false;
    };
    let never = std::sync::atomic::AtomicBool::new(false);
    [format!("{folder}{stem}.{HEAD_FILE_EXTENSION}"), format!("{folder}{name}/{HEAD_COPY}")].iter().any(
        |head| {
            read_source(dir, Path::new(head), HEAD_FILE_BYTES, &never).is_ok_and(|r| {
                matches!(
                    parallaxcraft_project::HeadFile::parse(&r.bytes),
                    Ok(_) | Err(parallaxcraft_project::ProjectError::UnsupportedFormat(_))
                )
            })
        },
    )
}

/// The reason why the name rules exclude a file name, if they do.
fn name_rule(name: &str) -> Option<&'static str> {
    if name.starts_with('.') {
        Some("hidden")
    } else if SYSTEM_FILES.iter().any(|s| s.eq_ignore_ascii_case(name)) {
        Some("system_file")
    } else if !name
        .rsplit_once('.')
        .is_some_and(|(_, ext)| IMAGE_EXTENSIONS.iter().any(|e| e.eq_ignore_ascii_case(ext)))
    {
        Some("not_an_image_name")
    } else {
        None
    }
}

/// The reason why a listed path of `dir` is not read, if it is not; a file-system error is a
/// source failure.
fn file_rule(
    check: &dyn Fn() -> Result<(), TaskFailure>,
    dir: &Dir,
    root: &str,
    path: &str,
) -> Result<Option<&'static str>, TaskFailure> {
    let name = path.rsplit('/').next().unwrap_or(path);
    let kind = dir
        .symlink_metadata(path)
        .map_err(|e| TaskFailure::SourceUnreadable(format!("{root}/{path}: {e}")))?;
    check()?;
    Ok(if name.starts_with('.') {
        Some("hidden")
    } else if kind.is_symlink() {
        Some("link_not_followed")
    } else if !kind.is_file() {
        Some("not_a_file")
    } else {
        name_rule(name)
    })
}

/// The listing of `root` with the size of each file, read side by side.
fn walk(env: &dyn TaskEnv, root: &str, files: &[String]) -> Result<Listing, TaskFailure> {
    let dir = env.source_root(root)?;
    let mut listing = walk_files(&dir, &|| env.check_cancel(), root, files)?;
    let read = |n| env.source_read(n);
    listing.sizes = listing
        .files
        .par_iter()
        .map(|path| {
            env.check_cancel()?;
            Ok(listed_file(&read, &dir, path))
        })
        .collect::<Result<_, TaskFailure>>()?;
    Ok(listing)
}

/// The photos that an ingest of `sources` would list, and the sum of their pixels from their
/// headers, before it runs (the preflight's time, plans/fv/jobs.md §4.7): the same walk and
/// rules as the listing task. The pixels of a file whose headers this decoder does not read are
/// those of the mean photo that it does read; `None` with no photo that it reads. `None` for a
/// root that cannot be walked: the listing task reports it.
pub fn photos_before_ingest(sources: &[crate::stage::SourceRoot]) -> Option<(u64, Option<u64>)> {
    let (mut photos, mut known, mut pixels) = (0u64, 0u64, 0u64);
    for s in sources {
        let (dir, _) = parallaxcraft_store::source::open_folder(Path::new(&s.root)).ok()?;
        let listing = walk_files(&dir, &|| Ok(()), &s.root, &s.files).ok()?;
        photos += listing.files.len() as u64;
        let sizes: Vec<ListedFile> =
            listing.files.par_iter().map(|path| listed_file(&|_| {}, &dir, path)).collect();
        for p in sizes.iter().filter_map(|f| f.profile) {
            known += 1;
            pixels += u64::from(p.width) * u64::from(p.height);
        }
    }
    let pixels = (known > 0).then(|| {
        u64::try_from(u128::from(pixels) * u128::from(photos) / u128::from(known)).unwrap_or(u64::MAX)
    });
    Some((photos, pixels))
}

fn walk_files(
    dir: &Dir,
    check: &dyn Fn() -> Result<(), TaskFailure>,
    root: &str,
    files: &[String],
) -> Result<Listing, TaskFailure> {
    let mut listing = Listing { root: root.to_string(), ..Listing::default() };
    if !files.is_empty() {
        let named: BTreeSet<&String> = files.iter().collect();
        for path in named {
            let parts: Vec<&str> = path.split('/').collect();
            let reason = if parts.iter().any(|p| p.is_empty() || *p == "." || *p == "..") {
                Some("outside_root")
            } else if parts.iter().any(|p| p.starts_with('.')) {
                Some("hidden")
            } else {
                file_rule(check, dir, root, path)?
            };
            match reason {
                Some(reason) => listing.excluded.push(Excluded { path: path.clone(), reason: reason.into() }),
                None => listing.files.push(path.clone()),
            }
        }
        return Ok(listing);
    }
    let mut stack: Vec<(String, usize)> = vec![(String::new(), 0)];
    let mut entries = 0usize;
    while let Some((folder, depth)) = stack.pop() {
        check()?;
        let list = parallaxcraft_store::source::list_folder(dir, Path::new(&folder))
            .map_err(|e| TaskFailure::SourceUnreadable(format!("{root}/{folder}: {e}")))?;
        for entry in list {
            entries += 1;
            if entries > MAX_ENTRIES {
                return Err(walk_limit(format!("{root}: more than {MAX_ENTRIES} entries")));
            }
            let Some(name) = entry.name.to_str() else {
                let shown = entry.name.to_string_lossy();
                listing
                    .excluded
                    .push(Excluded { path: format!("{folder}{shown}"), reason: "name_not_utf8".into() });
                continue;
            };
            let path = format!("{folder}{name}");
            let kind = dir
                .symlink_metadata(&path)
                .map_err(|e| TaskFailure::SourceUnreadable(format!("{root}/{path}: {e}")))?;
            let reason = if name.starts_with('.') {
                Some("hidden")
            } else if kind.is_symlink() {
                Some("link_not_followed")
            } else if kind.is_dir() {
                if is_project(dir, &folder, name) {
                    Some("project_storage")
                } else if depth + 1 > MAX_DEPTH {
                    return Err(walk_limit(format!("{root}: folders deeper than {MAX_DEPTH}")));
                } else {
                    stack.push((format!("{path}/"), depth + 1));
                    continue;
                }
            } else if !kind.is_file() {
                Some("not_a_file")
            } else {
                name_rule(name)
            };
            match reason {
                Some(reason) => listing.excluded.push(Excluded { path, reason: reason.into() }),
                None => listing.files.push(path),
            }
        }
    }
    listing.files.sort();
    listing.excluded.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(listing)
}

impl TaskKind for List {
    fn info(&self) -> KindInfo {
        KindInfo { id: "c01.list", version: 3, required: true, input_errors: &[], variants: 1 }
    }

    /// The headers of the files are read side by side.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { cpu: 8, ..Resources::TASK_DEFAULT }]
    }

    /// Items: the roots; the parameter `files.<n>` holds the file list of root `n`, one path
    /// per line.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let mut listings = Vec::new();
        for (n, root) in input.items.iter().enumerate() {
            let files: Vec<String> = input
                .params
                .get(&format!("files.{n}"))
                .map(|f| f.lines().map(str::to_string).collect())
                .unwrap_or_default();
            listings.push(walk(env, root, &files)?);
        }
        put_json(env.store(), env.scope(), LISTING_KIND, &listings, &Names::NONE)
    }
}

/// A thumbnail made by a read task: its name and its bytes, for the pack of the task.
type Thumbnail = (ContentHash, Vec<u8>);

/// The content of checked bytes: a reduced decode, metadata, thumbnail, image circle; or the
/// stable item error of these bytes. Every byte of the file is read by the reduced decode too, so
/// a damaged file is found here and not by a later stage.
fn describe(
    env: &dyn TaskEnv,
    bytes: &[u8],
    hash: ContentHash,
) -> Result<(ItemResult, Option<Thumbnail>), TaskFailure> {
    // Bytes of no supported format are a warning; a supported format that fails to decode is a
    // stable item error (owner decision pxc-8mm).
    let failed = |e: parallaxcraft_image::DecodeError| {
        let (code, detail, decoder) = (e.code().to_string(), e.to_string(), DECODER_VERSION.to_string());
        if e.is_unsupported_format() {
            ItemResult::NotSupported { hash, code, detail, decoder }
        } else {
            ItemResult::Error { hash, code, detail, decoder }
        }
    };
    let header = match parallaxcraft_image::read_header(bytes) {
        Ok(h) => h,
        Err(e) => return Ok((failed(e), None)),
    };
    let at_level = |level: u8| {
        let _decode = tracing::info_span!("decode", bytes = bytes.len(), level).entered();
        parallaxcraft_image::decode_level(bytes, &DECODE_LIMITS, level)
    };
    let small = match at_level(review::thumbnail_level(header.width, header.height)) {
        Ok(d) => d,
        Err(e) => return Ok((failed(e), None)),
    };
    env.check_cancel()?;
    let metadata = parallaxcraft_meta::read(bytes);
    // Only a photo with dark corners can show an image circle: it alone is decoded again, at the
    // level that the circle is measured on.
    let circle = if circle::dark_corners(&review::luma(&small), small.width, small.height) {
        let level = circle::work_level(header.width, header.height);
        match at_level(level) {
            Ok(d) => circle::image_circle(&review::luma(&d), d.width, d.height, level),
            Err(e) => return Ok((failed(e), None)),
        }
    } else {
        None
    };
    let thumb = review::thumbnail(&small, metadata.orientation.0)
        .map_err(|e| TaskFailure::Error { code: "thumbnail".into(), detail: e })?;
    let thumbnail = parallaxcraft_artifact::plain_hash(&thumb.jpeg);
    let content = ItemResult::Image(Box::new(ImageContent {
        hash,
        decoder: DECODER_VERSION.into(),
        kernel: review::KERNEL_VERSION,
        format: match header.format {
            parallaxcraft_image::ImageFormat::Jpeg => "jpeg",
            parallaxcraft_image::ImageFormat::Png => "png",
            parallaxcraft_image::ImageFormat::Tiff => "tiff",
        }
        .into(),
        width: header.width,
        height: header.height,
        bands: header.bands,
        bit_depth: header.bit_depth,
        metadata,
        thumbnail,
        thumbnail_size: [thumb.width, thumb.height],
        circle,
        profile: parallaxcraft_image::decode_profile(bytes).ok().flatten(),
    }));
    Ok((content, Some((thumbnail, thumb.jpeg))))
}

fn read_item(
    env: &dyn TaskEnv,
    dir: &Dir,
    root: &str,
    path: &str,
    known: &BTreeMap<ContentHash, &ImageContent>,
) -> Result<(Item, Option<Thumbnail>), TaskFailure> {
    let read = match read_source(dir, Path::new(path), MAX_FILE_BYTES, env.cancel()) {
        Ok(r) => r,
        Err(SourceError::Cancelled) => return Err(TaskFailure::Cancelled),
        Err(SourceError::TooLarge { limit }) => {
            return Err(TaskFailure::Error {
                code: "source_too_large".into(),
                detail: format!("{root}/{path} has more than {limit} bytes"),
            });
        }
        Err(e) => return Err(TaskFailure::SourceUnreadable(format!("{root}/{path}: {e}"))),
    };
    env.source_read(read.bytes.len() as u64);
    // A content result of the same bytes, decoder, and kernels: taken after the read, when its
    // thumbnail is still in the store.
    let reuse = known.get(&read.hash).filter(|c| {
        matches!(env.store().check(&c.thumbnail), Ok(parallaxcraft_store::Existence::Present(_)))
    });
    // The metadata is read again (no decode): a content of an earlier kernel gains the fields
    // read since (the capture time and position of pair selection, pxc-o58).
    let (result, thumbnail) = match reuse {
        Some(content) => {
            let metadata = parallaxcraft_meta::read(&read.bytes);
            (ItemResult::Image(Box::new(ImageContent { metadata, ..(*content).clone() })), None)
        }
        None => describe(env, &read.bytes, read.hash)?,
    };
    Ok((Item { root: root.into(), path: path.into(), bytes: read.bytes.len() as u64, result }, thumbnail))
}

impl TaskKind for Read {
    fn info(&self) -> KindInfo {
        KindInfo { id: "c01.read", version: 10, required: false, input_errors: &[], variants: 1 }
    }

    /// One CPU slot per file (the scheduler grants at most the node's slots): the files are
    /// read and described in parallel. A fixed cap of 8 left three quarters of a 32-slot node
    /// idle while ingest was the only stage running (pxc-sntb). The plan lowers the slots where
    /// the node's memory holds fewer of the batch's decodes at once (parameter `threads`).
    fn resources(&self, items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let cpu = u32::try_from(items.len()).unwrap_or(u32::MAX).max(1);
        let cpu =
            params.get(THREADS_PARAM).and_then(|t| t.parse().ok()).map_or(cpu, |t: u32| cpu.min(t.max(1)));
        vec![Resources { cpu, ..Resources::TASK_DEFAULT }]
    }

    /// The bytes and the reduced decodes of the files side by side ([`read_size`]): a 27 MP
    /// photo's reduced decode holds its output and a band of rows when it runs in bands, 222 MB
    /// of coefficients and planes when it decodes the whole image (pxc-80g9, pxc-aykl).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(MEMORY_PARAM)?.parse().ok()
    }

    /// Items: paths in the root `root`; input: the inventory before this run, if any.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let root = input
            .params
            .get("root")
            .ok_or_else(|| TaskFailure::Error { code: "bad_task".into(), detail: "no root".into() })?;
        let previous: Option<Inventory> =
            input.inputs.first().map(|p| read_inventory(env.store(), p)).transpose()?;
        let known: BTreeMap<ContentHash, &ImageContent> = previous
            .iter()
            .flat_map(|p| p.images.iter())
            .map(|i| &i.content)
            .filter(|c| c.decoder == DECODER_VERSION && c.kernel == review::KERNEL_VERSION)
            .map(|c| (c.hash, c))
            .collect();
        let dir = env.source_root(root)?;
        // Each file alone, in parallel (the task's pool); the manifest in item order, and the
        // first failure in item order, as the serial loop gives them.
        let read: Vec<_> = input
            .items
            .par_iter()
            .map(|path| {
                env.check_cancel()?;
                read_item(env, &dir, root, path, &known)
            })
            .collect();
        let read = read.into_iter().collect::<Result<Vec<_>, _>>()?;
        let (items, made): (Vec<_>, Vec<_>) = read.into_iter().unzip();
        let names = Names::needs(items.iter().filter_map(|i: &Item| match &i.result {
            ItemResult::Image(content) => Some(content.thumbnail),
            _ => None,
        }));
        let packed = made.into_iter().flatten().collect();
        put_json_packed(env.store(), env.scope(), ITEMS_KIND, &ItemManifest { items }, &names, packed)
    }
}

/// The mask of one image of a read batch.
fn mask_item(
    env: &dyn TaskEnv,
    dir: &Dir,
    import: &parallaxcraft_types::MaskImport,
    item: &Item,
) -> Result<Option<MaskItem>, TaskFailure> {
    let ItemResult::Image(content) = &item.result else { return Ok(None) };
    let file = import.mask_path(&item.path);
    let read = match read_source(dir, Path::new(&file), MAX_MASK_BYTES, env.cancel()) {
        Ok(r) => r,
        Err(SourceError::NotFound) => {
            return Ok(Some(MaskItem {
                root: item.root.clone(),
                path: item.path.clone(),
                file,
                result: MaskResult::NoFile,
            }));
        }
        Err(SourceError::Cancelled) => return Err(TaskFailure::Cancelled),
        Err(SourceError::TooLarge { limit }) => {
            let result = MaskResult::Refused {
                code: "mask_too_large".into(),
                detail: format!("more than {limit} bytes"),
            };
            return Ok(Some(MaskItem { root: item.root.clone(), path: item.path.clone(), file, result }));
        }
        Err(e) => return Err(TaskFailure::SourceUnreadable(format!("{}/{file}: {e}", import.folder))),
    };
    env.source_read(read.bytes.len() as u64);
    let result = match parallaxcraft_image::mask::read_mask(
        &read.bytes,
        content.width,
        content.height,
        DECODE_LIMITS.max_bytes,
    ) {
        Ok(mask) => {
            let total = u64::from(content.width) * u64::from(content.height);
            let excluded = total - mask.valid_count();
            let valid = env.store().put(env.scope(), &mask.encode(), NameRule::Plain)?.name;
            MaskResult::Mask { hash: read.hash, valid, excluded }
        }
        Err(e) => MaskResult::Refused { code: e.code().into(), detail: e.to_string() },
    };
    Ok(Some(MaskItem { root: item.root.clone(), path: item.path.clone(), file, result }))
}

impl TaskKind for Mask {
    fn info(&self) -> KindInfo {
        KindInfo { id: "c01.mask", version: 2, required: false, input_errors: &[], variants: 1 }
    }

    fn resources(&self, items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        let cpu = u32::try_from(items.len()).unwrap_or(u32::MAX).max(1);
        vec![Resources { cpu, ..Resources::TASK_DEFAULT }]
    }

    /// Items: the paths of a read batch; input: that batch's item manifest; the parameter
    /// `masks` is the mask import (its canonical text). One mask item per image read.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let bad = |detail: &str| TaskFailure::Error { code: "bad_task".into(), detail: detail.into() };
        let import = input
            .params
            .get(parallaxcraft_types::MASKS_KEY)
            .ok_or_else(|| bad("no mask import"))
            .and_then(|t| parallaxcraft_types::MaskImport::from_text(t).map_err(|e| bad(&e)))?;
        let [manifest] = input.inputs.as_slice() else { return Err(bad("one input: the item manifest")) };
        let manifest: ItemManifest = get_json(env.store(), manifest, ITEMS_KIND)?;
        let dir = env.source_root(&import.folder)?;
        let found: Vec<_> = manifest
            .items
            .par_iter()
            .map(|item| {
                env.check_cancel()?;
                mask_item(env, &dir, &import, item)
            })
            .collect();
        let items: Vec<MaskItem> =
            found.into_iter().collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect();
        let valid = items.iter().filter_map(|i| match &i.result {
            MaskResult::Mask { valid, .. } => Some(*valid),
            _ => None,
        });
        put_json(env.store(), env.scope(), MASKS_KIND, &items, &Names::needs(valid))
    }
}

impl TaskKind for Index {
    fn info(&self) -> KindInfo {
        KindInfo { id: "c01.index", version: 4, required: true, input_errors: &[], variants: 1 }
    }

    /// From the listed files ([`index_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(MEMORY_PARAM)?.parse().ok()
    }

    /// Inputs: the listing; then the inventory before this run when the parameter `previous`
    /// is `1`; then the item manifests of the read tasks.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let bad = |detail: &str| TaskFailure::Error { code: "bad_task".into(), detail: detail.into() };
        let mut inputs = input.inputs.iter();
        let listing = inputs.next().ok_or_else(|| bad("no listing"))?;
        let listings: Vec<Listing> = get_json(env.store(), listing, LISTING_KIND)?;
        let previous: Option<Inventory> = if input.params.get("previous").map(String::as_str) == Some("1") {
            Some(read_inventory(env.store(), inputs.next().ok_or_else(|| bad("no previous inventory"))?)?)
        } else {
            None
        };
        let mut read: BTreeMap<(String, String), Item> = BTreeMap::new();
        let mut masks: BTreeMap<(String, String), MaskItem> = BTreeMap::new();
        for manifest in inputs {
            // The manifests of the read and the mask tasks, by their kind (a skipped task gives
            // none, so their count says nothing).
            if env.store().head(manifest, &READ_BUDGET)?.kind() == MASKS_KIND {
                let items: Vec<MaskItem> = get_json(env.store(), manifest, MASKS_KIND)?;
                masks.extend(items.into_iter().map(|m| ((m.root.clone(), m.path.clone()), m)));
                continue;
            }
            let manifest: ItemManifest = get_json(env.store(), manifest, ITEMS_KIND)?;
            for item in manifest.items {
                read.insert((item.root.clone(), item.path.clone()), item);
            }
        }
        let settings = inventory::ReduceSettings {
            calibration: input.params.get("xmp_calibration").map(String::as_str) != Some("off"),
            accuracy: input.params.get("xmp_accuracy").map(String::as_str) == Some("on"),
            edits: parallaxcraft_types::SensorEdits::of_settings(&input.params).map_err(|e| bad(&e))?,
            use_changed: parallaxcraft_types::UseChanged::of_settings(&input.params).map_err(|e| bad(&e))?,
        };
        let import = input
            .params
            .get(parallaxcraft_types::MASKS_KEY)
            .map(|t| parallaxcraft_types::MaskImport::from_text(t))
            .transpose()
            .map_err(|e| bad(&e))?;
        // Every file of the listing in the canonical order: root order, then path bytes.
        let mut files = Vec::new();
        for l in &listings {
            let mut all: Vec<(&String, Option<&String>)> = l.files.iter().map(|f| (f, None)).collect();
            all.extend(l.excluded.iter().map(|e| (&e.path, Some(&e.reason))));
            all.sort();
            for (path, excluded) in all {
                let (root, path) = (l.root.clone(), path.clone());
                files.push(match (excluded, read.remove(&(root.clone(), path.clone()))) {
                    (Some(reason), _) => RunFile::Excluded { root, path, reason: reason.clone() },
                    (None, None) => RunFile::Skipped { root, path },
                    (None, Some(item)) => RunFile::Read {
                        root,
                        path,
                        bytes: item.bytes,
                        result: match item.result {
                            ItemResult::Image(content) => Ok(content),
                            ItemResult::Error { hash, code, detail, decoder } => {
                                Err(FileOutcome::Error { hash, code, detail, decoder })
                            }
                            ItemResult::NotSupported { hash, code, detail, decoder } => {
                                Err(FileOutcome::NotSupported { hash, code, detail, decoder })
                            }
                        },
                    },
                });
            }
        }
        let roots: Vec<String> = listings.iter().map(|l| l.root.clone()).collect();
        let (store, scope) = (env.store(), env.scope());
        let mut regions: BTreeMap<(u32, u32), ContentHash> = BTreeMap::new();
        let inventory = inventory::reduce(&roots, files, previous.as_ref(), &settings, |record, circle| {
            let (width, height) = (record.content.width, record.content.height);
            let mask =
                import.as_ref().map(|_| masks.get(&(record.source.root.clone(), record.source.path.clone())));
            let state = mask.map(|m| match m {
                Some(MaskItem { file, result: MaskResult::Mask { hash, excluded, .. }, .. }) => {
                    MaskState::Used { file: file.clone(), hash: *hash, excluded: *excluded }
                }
                Some(MaskItem { file, result: MaskResult::Refused { code, detail }, .. }) => {
                    MaskState::Refused { file: file.clone(), code: code.clone(), detail: detail.clone() }
                }
                Some(MaskItem { file, result: MaskResult::NoFile, .. }) => {
                    MaskState::NoFile { file: file.clone() }
                }
                // A skipped mask task: the file was not looked at.
                None => MaskState::Refused {
                    file: String::new(),
                    code: "mask_skipped".into(),
                    detail: "the mask task was skipped".into(),
                },
            });
            let used = mask.flatten().and_then(|m| match &m.result {
                MaskResult::Mask { hash, valid, .. } => Some((*hash, *valid)),
                _ => None,
            });
            if used.is_none() && circle.is_none() {
                if let Some(r) = regions.get(&(width, height)) {
                    return Ok((*r, state));
                }
                let region = UsableRegion {
                    width,
                    height,
                    region: "whole_image".into(),
                    valid: None,
                    mask: None,
                    circle: None,
                };
                let r =
                    put_json(store, scope, REGION_KIND, &region, &Names::NONE).map_err(|e| e.to_string())?;
                regions.insert((width, height), r);
                return Ok((r, state));
            }
            let mut valid = match used {
                Some((_, v)) => {
                    let bytes = store.get(&v, &READ_BUDGET).map_err(|e| e.to_string())?;
                    parallaxcraft_image::mask::ValidMask::decode(&bytes)?
                }
                None => parallaxcraft_image::mask::ValidMask::all_valid(width, height),
            };
            if let Some(c) = circle {
                valid.and_circle(c.centre, c.radius);
            }
            let valid = store.put(scope, &valid.encode(), NameRule::Plain).map_err(|e| e.to_string())?.name;
            let region = UsableRegion {
                width,
                height,
                region: "masked".into(),
                valid: Some(valid),
                mask: used.map(|(h, _)| h),
                circle,
            };
            let names = Names::needs([valid]);
            Ok((put_json(store, scope, REGION_KIND, &region, &names).map_err(|e| e.to_string())?, state))
        })
        .map_err(|e| TaskFailure::Error { code: "index".into(), detail: e })?;
        env.count(STAT_WORK_PHOTOS, inventory.images.len() as u64);
        let pixels = |i: &ImageRecord| u64::from(i.content.width) * u64::from(i.content.height);
        env.count(STAT_WORK_PIXELS, inventory.images.iter().map(pixels).sum());
        if let (Some(most), Some(least)) = (
            inventory.images.iter().max_by_key(|i| pixels(i)),
            inventory.images.iter().min_by_key(|i| pixels(i)),
        ) {
            use crate::task::{
                STAT_LARGEST_PHOTO_HEIGHT, STAT_LARGEST_PHOTO_WIDTH, STAT_SMALLEST_PHOTO_HEIGHT,
                STAT_SMALLEST_PHOTO_WIDTH,
            };
            env.count(STAT_LARGEST_PHOTO_WIDTH, u64::from(most.content.width));
            env.count(STAT_LARGEST_PHOTO_HEIGHT, u64::from(most.content.height));
            env.count(STAT_SMALLEST_PHOTO_WIDTH, u64::from(least.content.width));
            env.count(STAT_SMALLEST_PHOTO_HEIGHT, u64::from(least.content.height));
        }
        put_json(store, scope, INVENTORY_KIND, &inventory, &inventory.names())
    }
}

/// The ingest package.
#[derive(Debug)]
pub struct Ingest;

pub static STAGE: Ingest = Ingest;

impl StagePackage for Ingest {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    fn reads_sources(&self) -> bool {
        true
    }

    fn read_key(
        &self,
        store: &dyn parallaxcraft_store::ArtifactStore,
        result: ContentHash,
    ) -> Result<ContentHash, StageError> {
        Ok(inventory_key(store, &result)?)
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let Some(list) = inputs.tasks.iter().find(|t| t.name == "list") else {
            if inputs.sources.is_empty() {
                return Err(StageError::Invalid("the block has no source folder".into()));
            }
            probe_roots(inputs.sources)?;
            let mut params = BTreeMap::new();
            for (n, s) in inputs.sources.iter().enumerate().filter(|(_, s)| !s.files.is_empty()) {
                params.insert(format!("files.{n}"), s.files.join("\n"));
            }
            let task = PlannedTask {
                name: "list".into(),
                kind: &LIST,
                items: inputs.sources.iter().map(|s| s.root.clone()).collect(),
                item_specs: vec![],
                inputs: vec![],
                after: vec![],
                after_items: vec![],
                params,
            };
            return Ok(Planned { tasks: vec![task], complete: false });
        };
        let listing =
            list.output.ok_or_else(|| StageError::Invalid("the listing task has no output".into()))?;
        let listings: Vec<Listing> = get_json(inputs.store, &listing, LISTING_KIND)?;
        // The product before this run, with its source map: a known image keeps its identity
        // also at a new path, and other bytes at its path are a change.
        let previous = inputs.current;
        // The C1 settings that the index and the mask tasks read, in canonical text.
        let setting = |key: &str| inputs.settings.get(key).cloned();
        let masks = setting(parallaxcraft_types::MASKS_KEY);
        let mut tasks = Vec::new();
        let mut mask_tasks = Vec::new();
        for listing in &listings {
            if listing.sizes.len() != listing.files.len() {
                return Err(StageError::Invalid("the listing has no size for each file".into()));
            }
            for (batch, sizes) in listing.files.chunks(BATCH).zip(listing.sizes.chunks(BATCH)) {
                let mut params = BTreeMap::new();
                params.insert("root".to_string(), listing.root.clone());
                let (threads, memory) = read_size(sizes, &inputs.budget);
                params.insert(THREADS_PARAM.to_string(), threads.to_string());
                params.insert(MEMORY_PARAM.to_string(), memory.to_string());
                let name = format!("read-{}", tasks.len() + 1);
                if let Some(m) = &masks {
                    mask_tasks.push(PlannedTask {
                        name: format!("mask-{}", tasks.len() + 1),
                        kind: &MASK,
                        items: batch.to_vec(),
                        item_specs: vec![],
                        inputs: vec![],
                        after: vec![name.clone()],
                        after_items: vec![],
                        params: BTreeMap::from([(parallaxcraft_types::MASKS_KEY.to_string(), m.clone())]),
                    });
                }
                tasks.push(PlannedTask {
                    name,
                    kind: &READ,
                    items: batch.to_vec(),
                    item_specs: vec![],
                    inputs: previous.into_iter().collect(),
                    after: vec![],
                    after_items: vec![],
                    params,
                });
            }
        }
        tasks.extend(mask_tasks);
        let after = tasks.iter().map(|t| t.name.clone()).collect();
        let mut params = BTreeMap::from([(
            MEMORY_PARAM.to_string(),
            index_memory(&listings, masks.is_some()).to_string(),
        )]);
        if previous.is_some() {
            params.insert("previous".to_string(), "1".to_string());
        }
        for key in [
            parallaxcraft_types::SENSOR_EDITS_KEY,
            parallaxcraft_types::MASKS_KEY,
            parallaxcraft_types::USE_CHANGED_KEY,
            "xmp_calibration",
            "xmp_accuracy",
        ] {
            if let Some(v) = setting(key) {
                params.insert(key.to_string(), v);
            }
        }
        tasks.push(PlannedTask {
            name: "index".into(),
            kind: &INDEX,
            items: vec![],
            item_specs: vec![],
            inputs: std::iter::once(listing).chain(previous).collect(),
            after,
            after_items: vec![],
            params,
        });
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let task = |name: &str| {
            inputs
                .tasks
                .iter()
                .find(|t| t.name == name)
                .and_then(|t| t.output)
                .ok_or_else(|| StageError::Invalid(format!("the {name} task has no output")))
        };
        let (index, listing) = (task("index")?, task("list")?);
        let inventory: Inventory = get_json(inputs.store, &index, INVENTORY_KIND)?;
        let listings: Vec<Listing> = get_json(inputs.store, &listing, LISTING_KIND)?;
        let listed: BTreeSet<(String, String)> = listings
            .iter()
            .flat_map(|l| {
                l.files.iter().chain(l.excluded.iter().map(|e| &e.path)).map(|p| (l.root.clone(), p.clone()))
            })
            .collect();
        inventory::check(&inventory, &listed)
            .map_err(|e| StageError::Invalid(format!("product check: {e}")))?;

        let count = |f: fn(&FileOutcome) -> bool| inventory.files.iter().filter(|r| f(&r.outcome)).count();
        let errors = count(|o| matches!(o, FileOutcome::Error { .. }));
        let skipped = count(|o| matches!(o, FileOutcome::Skipped));
        let not_supported = count(|o| matches!(o, FileOutcome::NotSupported { .. }));
        let excluded = count(|o| matches!(o, FileOutcome::Excluded { .. }));
        let eligible = inventory.eligible().count();
        let state = |s: fn(&ImageOutcome) -> bool| inventory.images.iter().filter(|i| s(&i.outcome)).count();
        let changed = state(|o| matches!(o, ImageOutcome::SourceChanged { .. }));
        let not_listed = state(|o| matches!(o, ImageOutcome::NotListed));
        let eligible_mask = |f: fn(&MaskState) -> bool| {
            inventory.eligible().filter(|i| i.mask.as_ref().is_some_and(f)).count()
        };
        let masked = eligible_mask(|m| matches!(m, MaskState::Used { .. }));
        let mask_refused = eligible_mask(|m| matches!(m, MaskState::Refused { .. }));
        let no_mask_file = eligible_mask(|m| matches!(m, MaskState::NoFile { .. }));
        let planned = inventory.files.len() - excluded;
        let mut missing = BTreeMap::new();
        for (code, n) in [("item_errors", errors), ("skipped", skipped)] {
            if n > 0 {
                missing.insert(code.to_string(), n.to_string());
            }
        }
        let limits = image_list_limits(&inventory);
        let partial = !missing.is_empty() || changed > 0 || not_listed > 0 || mask_refused > 0;
        // The inventory with no location, and the source map apart (D14.11).
        let identities: BTreeMap<String, String> =
            inputs.sources.iter().map(|s| (s.root.clone(), s.identity.clone())).collect();
        let (core, map) = inventory.split(&identities);
        let core = put_json(inputs.store, scope, INVENTORY_KIND, &core, &core.names())?;
        let map = put_json(inputs.store, scope, SOURCES_KIND, &map, &Names::NONE)?;
        let mut content = ProductContent {
            product: INFO.output.into(),
            product_version: PRODUCT_VERSION,
            payloads: vec![
                RoleHash { role: INVENTORY_ROLE.into(), hash: core },
                RoleHash { role: SOURCES_ROLE.into(), hash: map },
            ],
            inputs: vec![],
            frame: None,
            defines: vec![],
            solution_status: if partial { SolutionStatus::Partial } else { SolutionStatus::Complete },
            usable: BTreeMap::from([
                ("examined_files".to_string(), (planned - skipped).to_string()),
                ("eligible_images".to_string(), eligible.to_string()),
                ("failures".to_string(), errors.to_string()),
                ("not_supported_files".to_string(), not_supported.to_string()),
                (
                    "sensors".to_string(),
                    inventory.sensors.iter().filter(|s| s.merged_into.is_none()).count().to_string(),
                ),
            ]),
            items: ItemTally {
                planned: planned as u64,
                with_result: (planned - errors - skipped) as u64,
                missing,
            },
            limits,
        };
        if masked + mask_refused + no_mask_file > 0 {
            content.usable.insert("masked_images".into(), masked.to_string());
            content.usable.insert("images_without_mask_file".into(), no_mask_file.to_string());
        }
        content.normalise();
        let (_, bytes) = content.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
        let header = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        Ok(Assembled::Product { header, content: Box::new(content) })
    }
}
