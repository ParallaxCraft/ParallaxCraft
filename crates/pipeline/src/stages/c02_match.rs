//! C2 features and matching (MVP-C2; plans/fv/sparse.md §5.2 to §5.4; plans/fv/jobs.md §4.4
//! "Match tasks and verification"). The method is in `parallaxcraft-features` and
//! `parallaxcraft-match` (layer 2); this module has the task contracts and the plug-in places.
//!
//! # Task kinds
//!
//! | Kind | Round | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- | --- |
//! | `c02.features` | 1 | batches of up to [`FEATURE_BATCH`] eligible images that the user did not exclude, each image an item; an image another committed batch holds, alone | skippable; stable item error `decode_refused` | the region of each image; the source bytes, checked against the pinned hash | a `c02.features` for each image, and the item manifest |
//! | `c02.pairs` | 1, by similarity 1b | one task | required | the inventory product; by similarity the global descriptors and the feature set of each image (`features`) | `c02.pairs` |
//! | `c02.global` | 1b, by similarity only | batches of up to [`GLOBAL_SETS`] distinct feature sets, each set an item named by its first image; a set another committed batch holds, alone | skippable | the feature set of each item; the method with its codebook (`method`) as item parameter | a `c02.global` for each set, and the item manifest |
//! | `c02.match.group` | 2 | runs of up to [`GROUP_PAIRS`] pairs with both feature sets, in list order, within a feature-byte bound (jobs §4.4 "Match and verify"); a pair another committed group holds, alone; GPU variant first | skippable | the feature sets of its pairs, each once; its pairs as items `a-b`, each with its two feature sets as item inputs | a `c02.candidates` for each pair, and the item manifest |
//! | `c02.verify` | 2 | runs of up to [`VERIFY_PAIRS`] pairs of one match group; pairs whose candidates committed groups hold, in runs of up to [`VERIFY_PAIRS`] from those candidates after their groups are bound, and a pair another committed verification holds, alone (pxc-44s2) | skippable | the feature sets of its pairs, each once, and the candidates of each pair bound by item; its pairs as items `a-b`, each with its two feature sets and its candidates as item inputs, and the start calibrations | a `c02.verified` for each pair, and the item manifest |
//!
//! A group's candidates are the bytes a single-pair search gives, in any group and order, so an
//! item's result does not depend on its batch.
//!
//! The batches publish their item outputs packed in their item manifest (plans/fv/platform.md
//! §3.4 "Pack files"): one publication a task, not one an item (pxc-q6v8). Each output keeps its
//! own name, and the store reads it from its range in the manifest.
//! | `c02.rescue.propose` | 3, by similarity only, when the verified pairs leave separate parts, or parts that weak links alone join | one task | required | the pair list and the global descriptors; the feature set of each image (`features`); the parts; the budget; the search (`index`) where a part has an approximate one | `c02.rescue.proposed`: the pairs to check |
//! | `c02.rescue.check` | 3, after the proposals | runs of proposals, cut so that the node's memory holds the strong locations of their images ([`RescueRoom`]), of at most [`rescue::CHECK_PAIRS`] pairs; GPU variant first | required | the feature sets of its images; its pairs | `c02.rescue.checked`: the pairs with enough matches |
//! | `c02.rescue` | 3, after the checks | one task; then the new pairs as in round 2 | required | the pair list, the proposals and every check; the budget | `c02.pairs`: the list with the rescue pairs |
//! | `c02.match.group`, `c02.verify` of the exact re-match (M2-10) | 3, after the rescue pass, with a search policy other than the full exact search | groups `rematch-*` and verifications `rematchverify-*` as in round 2, of the critical links (classified from the heads of the verified pairs, and those the graph before the rescue pairs held) whose first result came from another search | skippable: the first result stays, the link stays provisional, and the report lists it (`critical_link_not_checked`) | as in round 2, the search the full exact one, the starts those of the first verification | the new result replaces the first in the view graph; both stay in the cache |
//! | `c02.sort` | 3 | slices of the pair list, by the inliers of their verified pairs ([`runs`]) | required | the verified pairs of its slice; the slice | `c02.run`: the slice's pair records and its inlier matches sorted in the quality order |
//! | `c02.tracks` | 3 | one task, one join of the runs merged (plans/fv/sparse.md §5.4 "Out-of-core tracks") | required | every feature set and run | `c02.tracks`, with the view graph |
//! | `c02.select` | 3 | one task | required | the tracks; the tie-point limit | `c02.selection` |
//!
//! The tasks of round 3 and the features declare their memory from their inputs (pxc-80g9): the
//! sizes of the photos and their decode profiles, the key points and inliers in the heads of the
//! feature sets and verified pairs. A join past the node's memory is refused with what it needs.
//!
//! The selection is its own task: a new tie-point limit selects again from the same tracks, and
//! a track rebuild selects again with no new match (plans/fv/platform.md §5.16).
//!
//! # What runs again (plans/fv/platform.md §5.16)
//!
//! The job system decides (plans/fv/jobs.md §4.3, §4.5): an unchanged stage is reused whole by
//! its stage key; otherwise every task is planned and the task cache, and for the items of
//! features, match and verification batches the item index ("Item keys inside batches"), give again what has
//! the same key, so a changed block computes only what changed:
//!
//! - features (an item): the same source bytes, region, limit N, detection size, decoder, and
//!   detector version and profile;
//! - candidates (an item): the same two feature sets and search version and profile;
//! - a verified pair (an item): the same candidates, the same two start calibrations, and
//!   verification version (a changed start verifies again; it never matches again);
//! - pairs: the same inventory, mode, and settings; tracks: the same image table and pair
//!   outcomes; selection: the same tracks and limit.
//!
//! The image id, the label, and the path are never part of the item keys: features belong to
//! the source content (plans/fv/platform.md §3.4 "Tables"). A task finds a photo by its content
//! hash in the job's image list, a location parameter outside every key: a moved photo keeps
//! its features.
//!
//! # Step parameters
//!
//! [`DETECTION_SIZE`], [`FEATURE_LIMIT`] with [`FEATURE_LIMIT_PER_MPX`], [`TIE_POINT_LIMIT`], and
//! [`PAIR_SELECTION`] with [`PAIRS_FILE`], [`PAIR_NEIGHBOURS`], [`PAIR_LOOP`], [`PAIR_BUDGET`] and
//! the shares of the budget (their rules are in [`crate::workflow`]). A given pair list is read
//! when the stage plans; the pairs task gets its pairs by image id, so they are part of its key,
//! and the file's content is part of the stage key. A selective mode gives the pairs task its
//! mode and every setting of it; "All pairs" gives none, so its keys are those of before the
//! modes. By similarity (`similarity`, and `combined`, the default) the pairs task runs after the
//! features (round 1b): one `c02.global` task per feature set makes its global descriptor over
//! the committed codebook (`parallaxcraft_match::global`), and the pairs task reads them with the
//! search's name (`index`) in its key. Both are planned on every run; the task cache gives an
//! unchanged result again.
//! The order and the positions come from the capture metadata stored at ingest. The detection size is the image size the detector starts at (full,
//! 1/2, 1/4, 1/8; positions stay in full-image pixels). The feature limit N keeps the strongest key points of an image in an exact grid quota; the
//! tie-point limit M is a minimum of tracks per image with a bounded surplus (D14.16).
//!
//! # The product `matches`
//!
//! Payloads: `pairs` (the pair list), `tracks` (tracks with the view graph and the outcome of
//! every planned pair; it references every feature set, candidate set, and verified pair), and
//! `selection`. [`read_matches`] reads it. With no pair (fewer than two eligible images) the
//! stage ends with no valid solution and the reason.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::OnceLock;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::matches::{
    CANDIDATES_SCHEMA, CandidateHeader, CandidateMatch, Candidates, Critical, DESCRIPTOR_LEN, FOCAL_KIND,
    FeatureSet, FocalCandidate, FocalStart, FocalState, GlobalHeader, GlobalSet, ImageDescriptor,
    ImageSelection, LinkState, MAX_KEYPOINTS, MatchesError, Observation, PairList, PairRecord, PairState,
    RescueReport, Selection, SelectionHeader, StartCalibration, TrackImage, Tracks, TracksHeader,
    TracksTable, Verified, VerifiedHeader, VerifyOutcome, WeakCut,
};
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_features::{DetectionSize, FeatureLimit};
use parallaxcraft_gpu::{
    ExecutionProfile, KernelEntry, KernelId, KernelRegistry, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};
use parallaxcraft_image::DecodedImage;
use parallaxcraft_match::global::{self, GlobalDescriptor};
use parallaxcraft_match::search::Rows;
use parallaxcraft_match::{
    focal, graph, pairs, rescue, search, search_gpu, select, shortlist, subset, tracks, verify,
};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET as BUDGET, TempScope};
use parallaxcraft_types::canonical::to_canonical_json;
use parallaxcraft_types::sensor::{CameraModelKind, StartSource};
use parallaxcraft_types::{
    ContentHash, EXCLUDED_IMAGES_KEY, ExcludedImages, ImageId, ItemResult, ItemSpec, Resources, SensorId,
    SolutionStatus,
};
use serde::{Deserialize, Serialize};

use super::c01_ingest::{self, ImageRecord, Inventory, UsableRegion};
use super::method_values;
use crate::info::C02 as INFO;
use crate::photo::{self, PhotoError};
use crate::sizing::Room;
use crate::stage::{
    Assembled, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage, TaskOutcome,
    get_json, put_json, put_packed_items,
};
use crate::task::{
    BatchItem, KindInfo, STAT_WORK_FEATURES, STAT_WORK_TIE_POINTS, TaskEnv, TaskFailure, TaskInput, TaskKind,
};
mod runs;

use crate::text::decode_text;
use crate::workflow::{
    DEFAULT_PAIR_BUDGET, DEFAULT_PAIR_NEIGHBOURS, DEFAULT_PAIR_RESCUE, DEFAULT_TIE_POINT_LIMIT,
    DETECTION_SIZE, FEATURE_LIMIT, FEATURE_LIMIT_PER_MPX, GUIDED_MATCHING, LOCAL_CONTRAST, MASK_KEYPOINTS,
    MASK_TIE_POINTS, MAX_FEATURE_LIMIT, MAX_PAIR_BUDGET, PAIR_BUDGET, PAIR_LOOP, PAIR_NEIGHBOURS,
    PAIR_RESCUE, PAIR_SELECTION, PAIR_SHARE_ORDER, PAIR_SHARE_OUTSIDE_WINDOW, PAIR_SHARE_POSITION,
    PAIRS_FILE, STATIONARY_FILTER, TIE_POINT_LIMIT, feature_limit, tie_point_limit,
};

// The limits of the step (crate::workflow) are those of the method.
const _: () = assert!(
    MAX_FEATURE_LIMIT <= MAX_KEYPOINTS
        && DEFAULT_TIE_POINT_LIMIT == select::DEFAULT_LIMIT
        && DEFAULT_PAIR_NEIGHBOURS == pairs::DEFAULT_NEIGHBOURS
        && DEFAULT_PAIR_BUDGET == pairs::DEFAULT_BUDGET
        && DEFAULT_PAIR_RESCUE == rescue::DEFAULT_BUDGET
        // The defaults of the shares in the step schema (crate::info) are 25 each.
        && pairs::DEFAULT_SHARES.order == 25
        && pairs::DEFAULT_SHARES.position == 25
        && pairs::DEFAULT_SHARES.outside_window == 25
);

/// The version of the product `matches`.
pub const PRODUCT_VERSION: u32 = 1;
/// The payload roles of the product.
pub const PAIRS_ROLE: &str = "pairs";
pub const TRACKS_ROLE: &str = "tracks";
pub const SELECTION_ROLE: &str = "selection";

const SEED_CONTEXT: &str = "parallaxcraft 2026-12 c02.verify seed";

/// The detection size of a step parameter text.
fn detection_size(text: &str) -> Result<DetectionSize, String> {
    DetectionSize::parse(text)
        .ok_or_else(|| format!("{text:?} is not a detection size (2x, full, 1/2, 1/4, 1/8)"))
}

/// The detection size and the two limits of a step; an absent one has its default.
fn limits(settings: &BTreeMap<String, String>) -> Result<(DetectionSize, FeatureLimit, u32), StageError> {
    let bad = |key: &str, m: String| StageError::Invalid(format!("{key}: {m}"));
    let size = match settings.get(DETECTION_SIZE) {
        Some(t) => detection_size(t).map_err(|m| bad(DETECTION_SIZE, m))?,
        None => DetectionSize::default(),
    };
    let per_mpx = match settings.get(FEATURE_LIMIT_PER_MPX) {
        Some(t) => t
            .parse::<u64>()
            .ok()
            .filter(|n| *n >= 1)
            .ok_or_else(|| bad(FEATURE_LIMIT_PER_MPX, format!("{t:?} is not a whole number from 1")))?,
        None => parallaxcraft_features::limit::DEFAULT_PER_MPX,
    };
    let feature = match settings.get(FEATURE_LIMIT) {
        Some(t) => feature_limit(t)
            .map_err(|m| bad(FEATURE_LIMIT, m))?
            .map_or(FeatureLimit::Auto(per_mpx), FeatureLimit::Count),
        None => FeatureLimit::Auto(per_mpx),
    };
    let tie = match settings.get(TIE_POINT_LIMIT) {
        Some(t) => tie_point_limit(t).map_err(|m| bad(TIE_POINT_LIMIT, m))?,
        None => DEFAULT_TIE_POINT_LIMIT,
    };
    Ok((size, feature, tie))
}

/// The most bytes of a pair file.
const MAX_PAIRS_FILE_BYTES: u64 = 16 << 20;

/// The pairs of a pair file by image id (`pair_selection = "list"`; the rules are at
/// [`PAIRS_FILE`]), in file order; a label that is not in the inventory is refused.
fn pairs_of_file(path: &Path, inventory: &Inventory) -> Result<Vec<[ImageId; 2]>, StageError> {
    use std::io::Read;
    let bad = |m: String| StageError::Invalid(format!("{PAIRS_FILE} {}: {m}", path.display()));
    let file = std::fs::File::open(path).map_err(|e| bad(e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PAIRS_FILE_BYTES + 1).read_to_end(&mut bytes).map_err(|e| bad(e.to_string()))?;
    if bytes.len() as u64 > MAX_PAIRS_FILE_BYTES {
        return Err(bad(format!("more than {MAX_PAIRS_FILE_BYTES} bytes")));
    }
    let text = decode_text(&bytes).map_err(|e| bad(e.to_string()))?;
    parse_pairs(&text, |label| inventory.images.iter().find(|i| i.label == label).map(|i| i.id)).map_err(bad)
}

/// The pairs of the text of a pair file, with the id of each label.
fn parse_pairs(text: &str, id_of: impl Fn(&str) -> Option<ImageId>) -> Result<Vec<[ImageId; 2]>, String> {
    let mut pairs = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let labels: Vec<&str> = if line.contains(',') {
            line.split(',').map(str::trim).collect()
        } else {
            line.split_whitespace().collect()
        };
        let [a, b] = labels.as_slice() else {
            return Err(format!("line {}: not two image labels", n + 1));
        };
        let id = |label: &str| {
            id_of(label).ok_or_else(|| format!("line {}: no image is labelled {label:?}", n + 1))
        };
        let (a, b) = (id(a)?, id(b)?);
        if a == b {
            return Err(format!("line {}: a pair of one image", n + 1));
        }
        pairs.push([a, b]);
    }
    Ok(pairs)
}

/// How the pairs are chosen (plans/fv/sparse.md §5.3): the step setting `pair_selection` with
/// the settings of its mode.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pairing {
    All,
    /// The pairs of the pair file, by image id, in file order.
    List(Vec<[ImageId; 2]>),
    Order {
        neighbours: u32,
        closed: bool,
        budget: u32,
    },
    Position {
        neighbours: u32,
        budget: u32,
    },
    Similarity {
        neighbours: u32,
        budget: u32,
        search: pairs::Search,
    },
    Combined {
        neighbours: u32,
        closed: bool,
        budget: u32,
        shares: pairs::Shares,
        search: pairs::Search,
    },
}

/// The pairs task's parameter of the search of the similarity modes (sparse §5.3: the index and
/// its parameters are inputs of the key; [`pairs::Search::key`]).
const SIMILARITY_INDEX: &str = "index";
/// The pairs task's parameter of the feature set of each eligible image that has one (`id:hash`,
/// split by spaces), so that it knows the image of each global descriptor it reads.
const FEATURES_PARAM: &str = "features";

/// The key of the selective mode in the pairs task's parameters (none for "All pairs" and a list,
/// whose keys are those of before the selective modes).
const PAIR_MODE_PARAM: &str = "mode";

impl Pairing {
    /// From step settings or task parameters: the mode and the settings of the mode, an absent
    /// one with its default (`pairs` given: the pairs of a list task). An absent mode is the
    /// step's default, `combined`; in task parameters it is "All pairs", whose task keys are
    /// those of before the modes.
    fn of(params: &BTreeMap<String, String>, mode_key: &str) -> Result<Self, String> {
        let number = |key: &str, default: u32| -> Result<u32, String> {
            params.get(key).map_or(Ok(default), |t| {
                t.parse::<u32>()
                    .ok()
                    .filter(|n| (1..=MAX_PAIR_BUDGET).contains(n))
                    .ok_or_else(|| format!("{key}: {t:?} is not a whole number 1 to {MAX_PAIR_BUDGET}"))
            })
        };
        let neighbours = number(PAIR_NEIGHBOURS, DEFAULT_PAIR_NEIGHBOURS)?;
        let budget = number(PAIR_BUDGET, DEFAULT_PAIR_BUDGET)?;
        let closed = || match params.get(PAIR_LOOP).map(String::as_str) {
            None | Some("open") => Ok(false),
            Some("closed") => Ok(true),
            Some(other) => Err(format!("{PAIR_LOOP}: {other:?} is not open or closed")),
        };
        let percent = |key: &str, default: u32| -> Result<u32, String> {
            params.get(key).map_or(Ok(default), |t| {
                t.parse::<u32>()
                    .ok()
                    .filter(|n| *n <= 100)
                    .ok_or_else(|| format!("{key}: {t:?} is not a whole number 0 to 100"))
            })
        };
        let default = if mode_key == PAIR_MODE_PARAM { "all" } else { "combined" };
        // The search: named in task parameters; for step settings the block sets it
        // ([`Pairing::for_block`]).
        let search = match params.get(SIMILARITY_INDEX) {
            Some(text) if mode_key == PAIR_MODE_PARAM => pairs::Search::of_key(text)?,
            _ => pairs::Search::Exact,
        };
        Ok(match params.get(mode_key).map_or(default, String::as_str) {
            "all" => Pairing::All,
            "list" => Pairing::List(vec![]),
            "order" => Pairing::Order { neighbours, budget, closed: closed()? },
            "position" => Pairing::Position { neighbours, budget },
            "similarity" => Pairing::Similarity { neighbours, budget, search },
            // The step's default (sparse §5.3; measured on phone-28 in pxc-1dj).
            "combined" => {
                let d = pairs::DEFAULT_SHARES;
                let shares = pairs::Shares {
                    order: percent(PAIR_SHARE_ORDER, d.order)?,
                    position: percent(PAIR_SHARE_POSITION, d.position)?,
                    outside_window: percent(PAIR_SHARE_OUTSIDE_WINDOW, d.outside_window)?,
                };
                if !shares.valid() {
                    return Err(format!(
                        "{PAIR_SHARE_ORDER} and {PAIR_SHARE_POSITION} leave similarity no share: together below 100"
                    ));
                }
                Pairing::Combined { neighbours, closed: closed()?, budget, shares, search }
            }
            other => {
                return Err(format!(
                    "{PAIR_SELECTION}: {other:?} is not all, list, order, position, similarity or combined"
                ));
            }
        })
    }

    /// The parameters of the pairs task for this mode, every setting with its value (so that an
    /// absent setting and its default give one key).
    fn params(&self) -> BTreeMap<String, String> {
        let mut p = BTreeMap::new();
        match self {
            Pairing::All => {}
            Pairing::List(given) => {
                p.insert("pairs".to_string(), pairs_text(given));
            }
            Pairing::Order { neighbours, closed, budget } => {
                p.insert(PAIR_MODE_PARAM.to_string(), "order".to_string());
                p.insert(PAIR_NEIGHBOURS.to_string(), neighbours.to_string());
                p.insert(PAIR_LOOP.to_string(), if *closed { "closed" } else { "open" }.to_string());
                p.insert(PAIR_BUDGET.to_string(), budget.to_string());
            }
            Pairing::Position { neighbours, budget } => {
                p.insert(PAIR_MODE_PARAM.to_string(), "position".to_string());
                p.insert(PAIR_NEIGHBOURS.to_string(), neighbours.to_string());
                p.insert(PAIR_BUDGET.to_string(), budget.to_string());
            }
            Pairing::Similarity { neighbours, budget, search } => {
                p.insert(PAIR_MODE_PARAM.to_string(), "similarity".to_string());
                p.insert(PAIR_NEIGHBOURS.to_string(), neighbours.to_string());
                p.insert(PAIR_BUDGET.to_string(), budget.to_string());
                p.insert(SIMILARITY_INDEX.to_string(), search.key());
            }
            Pairing::Combined { neighbours, closed, budget, shares, search } => {
                p.insert(PAIR_MODE_PARAM.to_string(), "combined".to_string());
                p.insert(PAIR_NEIGHBOURS.to_string(), neighbours.to_string());
                p.insert(PAIR_LOOP.to_string(), if *closed { "closed" } else { "open" }.to_string());
                p.insert(PAIR_BUDGET.to_string(), budget.to_string());
                p.insert(PAIR_SHARE_ORDER.to_string(), shares.order.to_string());
                p.insert(PAIR_SHARE_POSITION.to_string(), shares.position.to_string());
                p.insert(PAIR_SHARE_OUTSIDE_WINDOW.to_string(), shares.outside_window.to_string());
                p.insert(SIMILARITY_INDEX.to_string(), search.key());
            }
        }
        p
    }

    /// The mode for a block of this many eligible images: the similarity modes with the search
    /// of its size ([`pairs::Search::for_block`]).
    fn for_block(self, images: usize) -> Self {
        match self {
            Pairing::Similarity { neighbours, budget, .. } => {
                Pairing::Similarity { neighbours, budget, search: pairs::Search::for_block(images) }
            }
            Pairing::Combined { neighbours, closed, budget, shares, .. } => Pairing::Combined {
                neighbours,
                closed,
                budget,
                shares,
                search: pairs::Search::for_block(images),
            },
            other => other,
        }
    }

    /// The most pairs the mode chooses of `images` images: every pair, the list's, or in the
    /// selective modes at most the budget's proposals per image (sparse §5.3 "Limit").
    fn most_pairs(&self, images: u64) -> u64 {
        let every = pairs::pair_count(images);
        match self {
            Pairing::All => every,
            Pairing::List(list) => list.len() as u64,
            Pairing::Order { budget, .. }
            | Pairing::Position { budget, .. }
            | Pairing::Similarity { budget, .. }
            | Pairing::Combined { budget, .. } => every.min(images * u64::from(*budget)),
        }
    }

    /// Whether the mode reads the features (by similarity): its pairs task runs after them.
    fn needs_features(&self) -> bool {
        matches!(self, Pairing::Similarity { .. } | Pairing::Combined { .. })
    }

    /// The pair list of the used images (ascending ids) of the inventory, with the global
    /// descriptor of each image that has one (by similarity).
    fn select(&self, used: &[&ImageRecord], globals: &BTreeMap<ImageId, GlobalDescriptor>) -> PairList {
        let ids: Vec<ImageId> = used.iter().map(|i| i.id).collect();
        match self {
            Pairing::All => pairs::all_pairs(&ids),
            Pairing::List(given) => pairs::listed(&ids, given),
            Pairing::Order { neighbours, closed, budget } => {
                let ordered: Vec<pairs::Ordered> = used.iter().copied().map(ordered).collect();
                pairs::by_order(&ordered, *neighbours, *closed, *budget)
            }
            Pairing::Position { neighbours, budget } => {
                pairs::by_position(&located(used), *neighbours, *budget)
            }
            Pairing::Similarity { neighbours, budget, search } => {
                let described: Vec<pairs::Described<'_>> =
                    used.iter().map(|i| pairs::Described { id: i.id, global: globals.get(&i.id) }).collect();
                pairs::by_similarity(&described, *neighbours, *budget, *search)
            }
            Pairing::Combined { neighbours, closed, budget, shares, search } => {
                let combined: Vec<pairs::Combined<'_>> = used
                    .iter()
                    .zip(located(used))
                    .map(|(i, l)| pairs::Combined {
                        order: ordered(i),
                        position: l.position,
                        global: globals.get(&i.id),
                    })
                    .collect();
                pairs::combined(&combined, *neighbours, *closed, *budget, *shares, *search)
            }
        }
    }
}

/// An image as the order sees it: its camera body (body serial, else make and model), its capture
/// time, and its label, all as stored at ingest (never the current file name).
fn ordered(image: &ImageRecord) -> pairs::Ordered {
    let m = &image.content.metadata;
    let body = match &m.body_serial {
        Some(serial) => format!("serial:{serial}"),
        None => format!("model:{}/{}", m.make.as_deref().unwrap_or(""), m.model.as_deref().unwrap_or("")),
    };
    pairs::Ordered {
        id: image.id,
        body,
        time_ms: m.capture_time.map(|t| t.order_ms()),
        label: image.label.clone(),
    }
}

/// The kind of altitude source of the Exif GPS altitude (above sea level). It is used as if it
/// were an ellipsoid height: a pair-selection heuristic only, never an observation (sparse §5.3).
const EXIF_GPS_ALTITUDE: u32 = 0;

/// The images in the local east-north-up frame of the block, whose origin is the image with the
/// lowest id that has a position. East and north of an image with no altitude are taken at
/// height 0; its altitude is never set to zero (it has no up coordinate).
fn located(used: &[&ImageRecord]) -> Vec<pairs::Located> {
    use parallaxcraft_georef::{Geodetic, LocalFrame};
    let geodetic = |g: parallaxcraft_meta::GpsPosition| Geodetic {
        latitude: g.latitude(),
        longitude: g.longitude(),
        height: g.altitude().unwrap_or(0.0),
    };
    // (0, 0) is kept in the metadata but is not a position (FE-018).
    let gps = |i: &ImageRecord| i.content.metadata.gps.filter(|g| g.is_position());
    let frame = used.iter().find_map(|i| gps(i)).map(|g| LocalFrame::at(geodetic(g)));
    used.iter()
        .map(|i| pairs::Located {
            id: i.id,
            position: gps(i).zip(frame).map(|(g, frame)| {
                let [east, north, up] = frame.of(geodetic(g));
                pairs::LocalPosition { east, north, up: g.altitude().map(|_| (EXIF_GPS_ALTITUDE, up)) }
            }),
        })
        .collect()
}

/// The pair list of the pairs task's parameter `pairs` (`a-b` by image id, split by spaces).
fn pairs_text(pairs: &[[ImageId; 2]]) -> String {
    pairs.iter().map(|[a, b]| format!("{a}-{b}")).collect::<Vec<_>>().join(" ")
}

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

fn bad_task(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "bad_task".into(), detail: detail.into() }
}

fn content_error(name: &ContentHash, e: MatchesError) -> TaskFailure {
    match e {
        MatchesError::Read(r) if !r.is_damage() => TaskFailure::Storage(format!("{name}: {r}")),
        e => wrong_input(format!("{name}: {e}")),
    }
}

fn method(id: &str, version: u32) -> String {
    format!("{id}/{version}")
}

fn kind_method(kind: &str) -> String {
    match kind {
        "search" => method(search::KERNEL_ID, search::KERNEL_VERSION),
        "verify" => method(verify::KERNEL_ID, verify::KERNEL_VERSION),
        "tracks" => method(tracks::KERNEL_ID, tracks::KERNEL_VERSION),
        _ => method(select::KERNEL_ID, select::KERNEL_VERSION),
    }
}

fn put(
    env: &dyn TaskEnv,
    encoded: Result<(ContentHash, Vec<u8>), MatchesError>,
) -> Result<ContentHash, TaskFailure> {
    let (name, bytes) = encoded.map_err(|e| bad_task(format!("encode: {e}")))?;
    let stored = env.store().put(env.scope(), &bytes, NameRule::Container)?.name;
    if stored != name {
        return Err(bad_task("the store gave another name"));
    }
    Ok(stored)
}

/// Publishes the item manifest of a batch with the output of each item packed in it
/// (plans/fv/platform.md §3.4 "Pack files"): one publication, its flushes paid once, instead of
/// one an item (pxc-q6v8). Each output is an item result of its item, `Ok` with its encoded bytes
/// or `Err` with a declared item error code; each keeps its own name.
fn put_packed(
    env: &dyn TaskEnv,
    items: &[String],
    outputs: Vec<Result<(ContentHash, Vec<u8>), String>>,
) -> Result<ContentHash, TaskFailure> {
    let _span = tracing::info_span!("store", items = outputs.len()).entered();
    if outputs.len() != items.len() {
        return Err(bad_task("a batch has another count of outputs than of items"));
    }
    let mut results = Vec::with_capacity(items.len());
    let mut packed = Vec::with_capacity(items.len());
    for (item, output) in items.iter().zip(outputs) {
        match output {
            Ok((name, bytes)) => {
                results.push(ItemResult::output(item, name));
                packed.push((name, bytes));
            }
            Err(code) => results.push(ItemResult::error(item, &code)),
        }
    }
    put_packed_items(env.store(), env.scope(), results, packed)
}

/// An encoded item output for [`put_packed`].
fn encoded(e: Result<(ContentHash, Vec<u8>), MatchesError>) -> Result<(ContentHash, Vec<u8>), TaskFailure> {
    e.map_err(|e| bad_task(format!("encode: {e}")))
}

fn read_bytes(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<u8>, TaskFailure> {
    Ok(store.get(name, &BUDGET)?)
}

/// Reads a feature set, checked; `points_only`: the key points without the descriptors.
pub fn read_features(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    points_only: bool,
) -> Result<FeatureSet, TaskFailure> {
    let bytes = read_bytes(store, name)?;
    let set = if points_only {
        FeatureSet::decode_points(&bytes, name, &BUDGET)
    } else {
        FeatureSet::decode(&bytes, name, &BUDGET)
    };
    set.map_err(|e| content_error(name, e))
}

/// Reads the header and the key points of a feature set by its chunks: a ranged read that leaves
/// the descriptors (five sixths of the set) on disk.
pub(crate) fn read_points(store: &dyn ArtifactStore, name: &ContentHash) -> Result<FeatureSet, TaskFailure> {
    let head = store.head(name, &BUDGET)?;
    let mut chunks = store.chunks(name, &head, &[1, 2], &BUDGET)?.into_iter();
    let (Some(header), Some(points)) = (chunks.next(), chunks.next()) else {
        return Err(wrong_input(format!("{name}: a feature set without its key points")));
    };
    FeatureSet::decode_point_chunks(&head, &header, &points).map_err(|e| content_error(name, e))
}

fn read_tracks(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Tracks, TaskFailure> {
    Tracks::decode(&read_bytes(store, name)?, name, &BUDGET).map_err(|e| content_error(name, e))
}

fn read_selection(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Selection, TaskFailure> {
    Selection::decode(&read_bytes(store, name)?, name, &BUDGET).map_err(|e| content_error(name, e))
}

fn read_pairs(store: &dyn ArtifactStore, name: &ContentHash) -> Result<PairList, TaskFailure> {
    PairList::decode(&read_bytes(store, name)?, name, &BUDGET).map_err(|e| content_error(name, e))
}

fn param<'a>(input: &'a TaskInput, key: &str) -> Result<&'a String, TaskFailure> {
    input.params.get(key).ok_or_else(|| bad_task(format!("no parameter {key}")))
}

/// The start calibration of an image: the start terms of its sensor at its stored size; none
/// for a sensor with no focal length.
pub fn start_calibration(inventory: &Inventory, image: &ImageRecord) -> Option<StartCalibration> {
    let sensor = &inventory.sensor(image.sensor)?.sensor;
    if sensor.start_source == StartSource::NoFocalLength || sensor.terms.f.is_nan() || sensor.terms.f <= 0.0 {
        return None;
    }
    Some(StartCalibration {
        model: sensor.model,
        width: image.content.width,
        height: image.content.height,
        terms: sensor.terms,
    })
}

fn calibration_text(c: &Option<StartCalibration>) -> Result<String, StageError> {
    let bytes = to_canonical_json(c).map_err(|e| StageError::Invalid(format!("a start calibration: {e}")))?;
    String::from_utf8(bytes).map_err(|e| StageError::Invalid(e.to_string()))
}

// ---------------------------------------------------------------------------------------------
// Task kinds.

#[derive(Debug)]
struct FeaturesTask;
#[derive(Debug)]
struct PairsTask;
#[derive(Debug)]
struct MatchGroupTask;
#[derive(Debug)]
struct VerifyTask;
#[derive(Debug)]
struct TracksTask;
#[derive(Debug)]
struct SelectTask;
#[derive(Debug)]
struct GlobalTask;
#[derive(Debug)]
struct FocalTask;
#[derive(Debug)]
struct RescueProposeTask;
#[derive(Debug)]
struct RescueCheckTask;
#[derive(Debug)]
struct RescueTask;

static FEATURES: FeaturesTask = FeaturesTask;
static PAIRS: PairsTask = PairsTask;
static MATCH_GROUP: MatchGroupTask = MatchGroupTask;
static VERIFY: VerifyTask = VerifyTask;
static TRACKS: TracksTask = TracksTask;
static SELECT: SelectTask = SelectTask;
static GLOBAL: GlobalTask = GlobalTask;
static FOCAL: FocalTask = FocalTask;
static RESCUE_PROPOSE: RescueProposeTask = RescueProposeTask;
static RESCUE_CHECK: RescueCheckTask = RescueCheckTask;
static RESCUE: RescueTask = RescueTask;
static KINDS: [&dyn TaskKind; 12] = [
    &FEATURES,
    &PAIRS,
    &MATCH_GROUP,
    &VERIFY,
    &runs::SORT,
    &TRACKS,
    &SELECT,
    &GLOBAL,
    &FOCAL,
    &RESCUE_PROPOSE,
    &RESCUE_CHECK,
    &RESCUE,
];

/// The parameter of a global descriptor task: the method with its codebook
/// ([`global::Codebook::method`]), so that another codebook is another key.
const GLOBAL_METHOD_PARAM: &str = "method";

/// The most pairs of one match task (plans/fv/jobs.md §4.4 "Match and verify": pairs grouped by
/// image, so that a task reuses its loaded features). On the GPU a group's turnaround in the job
/// system is paid once for all its pairs, and each image is uploaded once for them
/// (plans/speed.md §S4 "C2 descriptor matching").
pub const GROUP_PAIRS: usize = 64;

/// The feature bytes that the distinct images of one group may hold at most, from the feature
/// limit of each image (key points × 136 bytes): the group's memory stays bounded for large
/// images. At the default limit a full group of pairs of one image stays whole; most sets are
/// far below their limit, and the GPU keeps what fits by the real sizes
/// ([`search_gpu::RESIDENT_BYTES`]).
const GROUP_FEATURE_BYTES: u64 = 384 << 20;

/// The CPU threads of a group's CPU variant: its pairs run side by side in the task's pool.
const GROUP_THREADS: usize = 8;

/// The CPU threads of a verification: its pairs run side by side in the task's pool, heaviest
/// first. A pair's cost is uneven (on fullframe-2047 at 1/4 the slowest pair of a run of 64 took
/// 0.94 s of the run's 1.23 s on the average): on 8 threads the run waited on its slowest pair
/// with the other threads idle, and as a quarter of the node 4 runs filled it (pxc-9pw0).
const VERIFY_THREADS: usize = 4;

/// What a match group, a verification or a global descriptor task holds besides its own data:
/// the runner's resident memory from earlier tasks (a pipeline run's task peak counts it) and
/// the allocator's slack. Their measured peaks on `phone-28` and a set of 415 photos reach
/// 0.64 GiB (pxc-f8uz).
const MATCH_TASK_BASE: u64 = 704 << 20;

/// The bytes of one key point of a feature set, as read and as decoded: its record and its
/// descriptor.
const SET_KEYPOINT_BYTES: u64 = 28 + DESCRIPTOR_LEN as u64;

/// The bytes of one candidate or inlier match, decoded or encoded.
const MATCH_BYTES: u64 = 28;

/// The memory of a match group of feature sets with `sets` key points, whose `pairs` name them
/// by place: each set's file, the decoded set and its strong subset; each pair's matches,
/// decoded and encoded; the lists that the GPU search holds on the host. With `hashed` (some pair
/// takes the shortlist search), the hash tables of each set, at two key lengths at most in all
/// but odd groups: a length holds for a doubling of the key points.
fn match_group_memory(sets: &[u64], pairs: &[(u32, u32)], hashed: bool) -> u64 {
    let of = |k: u32| sets.get(k as usize).copied().unwrap_or(0);
    let read = sets.iter().sum::<u64>() * 3 * SET_KEYPOINT_BYTES;
    let matches: u64 = pairs.iter().map(|&(a, b)| of(a).max(of(b)) * 2 * MATCH_BYTES).sum();
    let lists: u64 =
        pairs.iter().map(|&(a, b)| search_gpu::list_bytes_of(of(a) as usize, of(b) as usize)).sum();
    let hashes = if hashed { sets.iter().sum::<u64>() * 2 * shortlist::KEYPOINT_BYTES } else { 0 };
    MATCH_TASK_BASE + read + matches + lists.min(search_gpu::HOST_LIST_BYTES) + hashes
}

/// The working data of the verification of one pair, per key point of its larger set: the
/// candidates, the correspondences of the samples and the second search.
const VERIFY_KEYPOINT_BYTES: u64 = 256;

/// The bytes of one key point of an image a in the descriptor rows of guided matching
/// ([`Rows`]): its descriptor as 16-bit values and its norm.
const ROW_KEYPOINT_BYTES: u64 = 2 * DESCRIPTOR_LEN as u64 + 4;

/// The memory of a verification task of `pairs` (the key points of their two sets) over
/// distinct sets of `sets` key points: every set stays (with its descriptors for guided
/// matching, `descriptors`, and the descriptor rows of each distinct image a, `rows_a` key
/// points in all) while up to [`VERIFY_THREADS`] more are read, as many pairs are verified at a
/// time, and the candidates of all pairs (read first, to order the pairs) and their results wait
/// to be published.
fn verify_memory(sets: &[u64], pairs: &[[u64; 2]], descriptors: bool, rows_a: u64) -> u64 {
    let held = if descriptors { SET_KEYPOINT_BYTES } else { 28 };
    let mut sizes = sets.to_vec();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let in_work: u64 = sizes.iter().take(VERIFY_THREADS).sum();
    let results: u64 = pairs.iter().map(|&[a, b]| a.max(b) * 2 * MATCH_BYTES).sum();
    MATCH_TASK_BASE
        + sets.iter().sum::<u64>() * held
        + in_work * (SET_KEYPOINT_BYTES + VERIFY_KEYPOINT_BYTES)
        + rows_a * ROW_KEYPOINT_BYTES
        + results
}

/// The memory of the global descriptors of a batch of sets of `keypoints`, made side by side on
/// up to [`GROUP_THREADS`] threads: for each set in work its file, the decoded set, and the nearest
/// codeword and residuals of each descriptor; and the encoded descriptor of each set.
fn global_memory(keypoints: &[u64]) -> u64 {
    let mut sizes = keypoints.to_vec();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let in_work: u64 = sizes.iter().take(GROUP_THREADS).sum();
    let components = (global::Codebook::builtin().map_or(0, |c| c.k()) * DESCRIPTOR_LEN) as u64;
    MATCH_TASK_BASE + in_work * 1024 + keypoints.len() as u64 * components * 4
}

/// The most feature sets of one global descriptor task: a descriptor takes less than the job
/// system takes to start and settle a task (0.9 s a task, one a set, on gopro-415: pxc-q6v8).
pub const GLOBAL_SETS: usize = 32;

/// The bytes of an image's record in the inventory as held by the pairs task.
const PAIRS_IMAGE_BYTES: u64 = 4 << 10;

/// The memory of the pairs task of `images` images whose global descriptors have `components`
/// components and whose mode chooses at most `pairs` pairs ([`Pairing::most_pairs`]): the file,
/// the decoded set and the clone of each descriptor, the inventory, and the pair list (as read
/// and as encoded).
fn pairs_memory(images: u64, components: u64, pairs: u64) -> u64 {
    MATCH_TASK_BASE + images * (3 * components * 2 + PAIRS_IMAGE_BYTES) + pairs * 16
}

/// The key point count of each of these feature sets, from their heads.
fn keypoints_of(
    inputs: &StageInputs<'_>,
    sets: impl IntoIterator<Item = ContentHash>,
) -> Result<BTreeMap<ContentHash, u64>, StageError> {
    let sets: Vec<ContentHash> = sets.into_iter().collect::<BTreeSet<_>>().into_iter().collect();
    let counts =
        runs::record_counts(inputs.store, &sets).map_err(|e| StageError::Unavailable(e.to_string()))?;
    Ok(sets.into_iter().zip(counts).collect())
}

impl TaskKind for FeaturesTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.features",
            version: parallaxcraft_features::sift::KERNEL_VERSION,
            required: false,
            input_errors: &["decode_refused"],
            variants: 1,
        }
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values(&[("detector", &parallaxcraft_features::sift::Settings::default())])
    }

    /// The GPU variant (plans/speed.md §S4 "C2 features"): the same detector on the device.
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_features::sift::KERNEL_ID)
    }

    /// One GPU place: a batch holds the device about a quarter of its attempt (its photos side
    /// by side, [`photos_at_once`]) and decodes and stores the rest, so eight batches in flight
    /// keep the device fed (pxc-rrb0).
    fn gpu_places(&self) -> u32 {
        1
    }

    /// The images of a batch run side by side, each on a CPU slot, with the memory of their
    /// decodes and detections ([`features_memory`], parameter `cpu_memory`).
    fn resources(&self, items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let images = items.len().clamp(1, FEATURE_BATCH);
        let memory = params
            .get(CPU_MEMORY_PARAM)
            .and_then(|m| m.parse().ok())
            .unwrap_or(Resources::TASK_DEFAULT.memory);
        vec![Resources { cpu: images as u32, memory, ..Resources::TASK_DEFAULT }]
    }

    /// What every variant holds at least, the GPU one too: the batch's photos decoded, a few
    /// decodes in flight, and the grey image the device gets ([`features_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(runs::PARAM_MEMORY)?.parse().ok()
    }

    /// The GPU variant's: the batch's staged samples and its photos on the device at once
    /// ([`features_gpu_memory`]).
    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(GPU_MEMORY_PARAM)?.parse().ok()
    }

    /// A batch of images with item specs (plans/fv/jobs.md §4.3 "Item keys inside batches"):
    /// the feature set of each image, or its stable item error `decode_refused`, in the item
    /// manifest. The images decode side by side; on the GPU their samples are staged and the
    /// pipelines compiled before the device is held, the device is held once for all of them,
    /// and several of them are on it at once ([`photos_at_once`]). Each image's set is the one
    /// it has alone: no state passes between the images.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let images = input
            .batch_items()?
            .into_iter()
            .map(|item| match item.inputs.as_slice() {
                [region] => ImageItem::of(env, &item.spec.params, *region),
                _ => Err(bad_task("a features item has one input: the region")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        use rayon::prelude::*;
        // An image with the local contrast option runs on the CPU also in a GPU attempt, outside
        // the device lease (the GPU detector has no form of it; a mask it applies, M1-16).
        let sets: Vec<Result<FeatureSet, TaskFailure>> = if input.on_gpu()
            && images.iter().any(|i| !i.needs_cpu())
        {
            let decoded: Vec<_> = images.par_iter().map(|i| i.decode(env, input)).collect();
            let mut sets: Vec<Option<Result<FeatureSet, TaskFailure>>> = Vec::with_capacity(images.len());
            let mut pixels = Vec::with_capacity(images.len());
            for d in decoded {
                match d {
                    Ok(d) => {
                        sets.push(None);
                        pixels.push(Some(d));
                    }
                    Err(e) => {
                        sets.push(Some(Err(e)));
                        pixels.push(None);
                    }
                }
            }
            let (on_gpu, on_cpu): (Vec<usize>, Vec<usize>) =
                (0..images.len()).filter(|&k| pixels[k].is_some()).partition(|&k| !images[k].needs_cpu());
            // Before the device is held: the pipelines compiled, and each photo's samples in a
            // staging of its own, so the hold has the copies to the device and not the
            // compilation or the host's copies into mapped memory (pxc-r4ie).
            let runner = env.gpu_runner()?;
            parallaxcraft_features::gpu::prepare(&runner).map_err(TaskFailure::from)?;
            let staged: Vec<std::sync::Mutex<Option<parallaxcraft_features::gpu::Staged>>> = (0..images
                .len())
                .into_par_iter()
                .map(|k| match pixels[k].as_ref() {
                    Some(image) if !images[k].needs_cpu() => {
                        parallaxcraft_features::gpu::stage(&runner, image)
                            .map(|s| std::sync::Mutex::new(Some(s)))
                            .map_err(TaskFailure::from)
                    }
                    _ => Ok(std::sync::Mutex::new(None)),
                })
                .collect::<Result<_, _>>()?;
            drop(runner);
            let gpu = env.gpu()?;
            let bytes: Vec<u64> =
                on_gpu.iter().filter_map(|&k| Some(images[k].device_bytes(pixels[k].as_ref()?))).collect();
            let staged_total: u64 = on_gpu
                .iter()
                .filter_map(|&k| {
                    Some(parallaxcraft_features::gpu::staged_bytes(samples_len(pixels[k].as_ref()?)))
                })
                .sum();
            let budget = input
                .params
                .get(GPU_MEMORY_PARAM)
                .and_then(|v| v.parse().ok())
                .unwrap_or(parallaxcraft_features::gpu::GPU_MEMORY);
            let at_once =
                photos_at_once(&bytes, rayon::current_num_threads(), budget.saturating_sub(staged_total));
            let next = std::sync::atomic::AtomicUsize::new(0);
            let done = std::sync::Mutex::new(Vec::with_capacity(on_gpu.len()));
            rayon::scope(|scope| {
                for _ in 0..at_once {
                    scope.spawn(|_| {
                        while let Some(&k) =
                            on_gpu.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                        {
                            let Some(image) = pixels[k].as_ref() else { continue };
                            let staged =
                                staged[k].lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
                            let set = images[k].extract(env, image, Some(&*gpu), staged);
                            done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((k, set));
                        }
                    });
                }
            });
            drop(gpu);
            let mut done = done.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
            done.extend(
                on_cpu
                    .into_par_iter()
                    .filter_map(|k| Some((k, images[k].extract(env, pixels[k].as_ref()?, None, None))))
                    .collect::<Vec<_>>(),
            );
            for (k, set) in done {
                sets[k] = Some(set);
            }
            let no_set = || bad_task("an image has no feature set");
            sets.into_iter().map(|s| s.unwrap_or_else(|| Err(no_set()))).collect()
        } else {
            images
                .par_iter()
                .map(|i| i.decode(env, input).and_then(|d| i.extract(env, &d, None, None)))
                .collect()
        };
        let encoded: Vec<_> = sets.into_par_iter().map(|s| s.and_then(|s| encoded(s.encode()))).collect();
        let mut outputs = Vec::with_capacity(encoded.len());
        for set in encoded {
            outputs.push(match set {
                Ok(named) => Ok(named),
                Err(TaskFailure::Error { code, .. }) if code == DECODE_REFUSED => Err(code),
                Err(e) => return Err(e),
            });
        }
        put_packed(env, &input.items, outputs)
    }
}

/// The stable item error of a features item: the pinned bytes do not decode with this decoder.
const DECODE_REFUSED: &str = "decode_refused";

/// The item parameter of a features item that names the decoder: a cached `decode_refused`, and
/// the pixels of a set, are outcomes of the pinned bytes and this decoder.
const DECODER_PARAM: &str = "decoder";

/// The most images of one features batch: a batch is one GPU turnaround for all its images. The
/// turnaround is the bound (pxc-23b): with four images the device waited for the reads and the
/// stores of the tasks in flight on a set of 415 photos (pxc-f246).
pub const FEATURE_BATCH: usize = 8;

/// The images of a features batch on the device at once, of images whose detections hold
/// `bytes` of device memory each: as many as the task has threads, while the largest of them
/// fit in `budget` together (the batch's GPU memory less its staged samples), and one at least
/// (pxc-rrb0). One image held the device about 120 ms on gopro-415 at 1/4 with the GPU 23 %
/// busy: its kernels wait for the read-backs of each octave (the candidate count, the refined
/// list, the orientations, the descriptors) and for the CPU steps between them, so several
/// images side by side keep the device busy while each waits. Eight at once were no faster
/// than four, two slower (pxc-r4ie). The kernels use no atomics and each image has buffers of
/// its own, so an image's set does not depend on the others.
fn photos_at_once(bytes: &[u64], threads: usize, budget: u64) -> usize {
    let mut sizes = bytes.to_vec();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let mut held = 0u64;
    let fit = sizes
        .iter()
        .take_while(|&&b| {
            held = held.saturating_add(b);
            held <= budget
        })
        .count();
    fit.min(threads).min(bytes.len()).max(1)
}

/// The parameter of the GPU memory of a features task's GPU variant ([`features_gpu_memory`]) and
/// of a match group's ([`search_gpu::group_device_bytes`]).
const GPU_MEMORY_PARAM: &str = "gpu_memory";

/// The GPU memory of a features batch's GPU variant (pxc-r4ie): every photo's samples, staged
/// before the hold ([`parallaxcraft_features::gpu::stage`]), and the detections of the largest
/// photos that run at once (as many as the variant's CPU slots, [`photos_at_once`]). On
/// gopro-415 at 1/4: 8 × 81 MB staged and 4 × 232 MB on the device, 1.6 GB.
fn features_gpu_memory(block: &Block, images: &[&ImageRecord]) -> u64 {
    use parallaxcraft_features::gpu::{GPU_CPU_SLOTS, device_bytes, staged_bytes};
    let reduction = block.size.reduction();
    let mut staged = 0u64;
    let mut detections = Vec::with_capacity(images.len());
    for i in images {
        let samples = i.content.decode_profile().output(0);
        staged = staged.saturating_add(staged_bytes(samples));
        let masked = detection_mask(block, i).is_some();
        detections.push(device_bytes(i.content.width, i.content.height, samples, reduction, masked));
    }
    detections.sort_unstable_by(|a, b| b.cmp(a));
    staged.saturating_add(detections.iter().take(GPU_CPU_SLOTS as usize).sum::<u64>())
}

/// The bytes of the decoded samples of `image`.
fn samples_len(image: &DecodedImage) -> u64 {
    match &image.samples {
        parallaxcraft_image::Samples::U8(v) => v.len() as u64,
        parallaxcraft_image::Samples::U16(v) => 2 * v.len() as u64,
    }
}

/// The parameter of the memory of a features task's CPU variant.
const CPU_MEMORY_PARAM: &str = "cpu_memory";

/// The memory of a features task of `images` on a node with `cpu` slots (pxc-80g9): its CPU
/// variant's (each image its bytes, its full-size decode, and the detection: 4 bytes a pixel of
/// the grey image and 28 a pixel at the detection size, measured on phone-28 and gopro-415 at
/// 1/4, 1/2 and full; the feature set), and what every variant holds (the GPU variant decodes
/// the whole batch on its slots before it takes the device, and sends one grey image at a time).
fn features_memory(block: &Block, images: &[&ImageRecord], cpu: u32) -> (u64, u64) {
    let base = c01_ingest::PHOTO_TASK_BASE;
    let reduction = block.size.reduction();
    let mut cpu_peaks = Vec::with_capacity(images.len());
    let (mut decoded, mut decoding, mut grey) = (0u64, Vec::with_capacity(images.len()), 0u64);
    for i in images {
        let profile = i.content.decode_profile();
        let pixels = u64::from(i.content.width) * u64::from(i.content.height);
        let detection = if reduction < 0 { pixels << 2 } else { pixels >> (2 * reduction) };
        let set = block.limit_of(i) * 200;
        let extract = 4 * pixels + 28 * detection + set;
        cpu_peaks.push(i.bytes + profile.peak(0) + extract + (16 << 20));
        decoded += i.bytes + profile.output(0);
        decoding.push(profile.peak(0) - profile.output(0));
        grey = grey.max(2 * 4 * pixels + set);
    }
    let largest = |mut v: Vec<u64>, n: u32| {
        v.sort_unstable_by(|a, b| b.cmp(a));
        v.iter().take(n.max(1) as usize).sum::<u64>()
    };
    let cpu_memory = base + largest(cpu_peaks, cpu.min(images.len() as u32));
    let every = base + decoded + largest(decoding, cpu.min(4)) + grey;
    // An image with the local contrast option runs on the CPU in a GPU attempt too.
    let every = if block.local_contrast { every.max(cpu_memory) } else { every };
    (cpu_memory, every)
}

/// The item parameter of what of the region acts in detection: `region` (the valid pixels of
/// the region: the mask and the image circle), or `circle` (the image circle only: the mask for
/// key points is off). Absent: the whole stored grid (the keys of the MVP).
const MASK_PARAM: &str = "mask";

/// What of an image's region acts in detection: its mask with the mask for key points on, the
/// image circle of its sensor in any case (sparse §5.1 "Usable source region").
fn detection_mask(block: &Block, image: &ImageRecord) -> Option<&'static str> {
    let masked = matches!(image.mask, Some(c01_ingest::MaskState::Used { .. }));
    let circle = block.inventory.sensor(image.sensor).is_some_and(|s| s.circle.is_some());
    if masked && block.mask_keypoints {
        Some("region")
    } else if circle {
        Some("circle")
    } else {
        None
    }
}

/// The item spec of the features of `image`, whose region is input `input` of its batch: its
/// content, limit, detection size and decoder in the key, and what of its region acts and the
/// local contrast option when they act (so the keys of the MVP stay). Where the photo is comes
/// from the job's image list, a location parameter of the task that no key covers (features
/// belong to the source content, plans/fv/platform.md §3.4 "Tables").
fn features_item(block: &Block, image: &ImageRecord, input: u32) -> ItemSpec {
    let mut params = BTreeMap::from([
        ("hash".to_string(), image.content.hash.to_hex()),
        ("limit".to_string(), block.limit_of(image).to_string()),
        (DETECTION_SIZE.to_string(), block.size.text().to_string()),
        (DECODER_PARAM.to_string(), parallaxcraft_image::DECODER_VERSION.to_string()),
    ]);
    if let Some(mask) = detection_mask(block, image) {
        params.insert(MASK_PARAM.to_string(), mask.to_string());
    }
    if block.local_contrast {
        params.insert(LOCAL_CONTRAST.to_string(), "on".to_string());
    }
    ItemSpec { inputs: vec![input], params, access: BTreeMap::new() }
}

/// The valid pixels that act in detection, from the region and the item's `mask` parameter.
fn mask_of(
    env: &dyn TaskEnv,
    region: &UsableRegion,
    which: Option<&str>,
) -> Result<Option<parallaxcraft_image::mask::ValidMask>, TaskFailure> {
    use parallaxcraft_image::mask::ValidMask;
    match which {
        None => Ok(None),
        Some("region") => {
            let Some(valid) = region.valid else { return Ok(None) };
            let bytes = env.store().get(&valid, &BUDGET)?;
            let mask = ValidMask::decode(&bytes)
                .map_err(|e| wrong_input(format!("the valid pixels {valid}: {e}")))?;
            if (mask.width(), mask.height()) != (region.width, region.height) {
                return Err(wrong_input("the valid pixels are not of the region's size"));
            }
            Ok(Some(mask))
        }
        Some("circle") => Ok(region.circle.as_ref().map(|c| {
            let mut mask = ValidMask::all_valid(region.width, region.height);
            mask.and_circle(c.centre, c.radius);
            mask
        })),
        Some(other) => Err(bad_task(format!("{MASK_PARAM} {other:?} is not known to this version"))),
    }
}

/// One image of a features task.
struct ImageItem {
    region_name: ContentHash,
    region: UsableRegion,
    hash: ContentHash,
    limit: u64,
    size: DetectionSize,
    /// The valid pixels that act in detection.
    mask: Option<parallaxcraft_image::mask::ValidMask>,
    local_contrast: bool,
}

impl ImageItem {
    /// From the item's parameters and its region.
    fn of(
        env: &dyn TaskEnv,
        params: &BTreeMap<String, String>,
        region_name: ContentHash,
    ) -> Result<Self, TaskFailure> {
        let get = |key: &str| params.get(key).ok_or_else(|| bad_task(format!("no parameter {key}")));
        if let Some(d) = params.get(DECODER_PARAM)
            && d != parallaxcraft_image::DECODER_VERSION
        {
            return Err(bad_task(format!(
                "this version decodes with {}",
                parallaxcraft_image::DECODER_VERSION
            )));
        }
        let region: UsableRegion = get_json(env.store(), &region_name, c01_ingest::REGION_KIND)?;
        if region.region != "whole_image" && region.region != "masked" {
            return Err(wrong_input(format!("the region {:?} is not known to this version", region.region)));
        }
        let mask = mask_of(env, &region, params.get(MASK_PARAM).map(String::as_str))?;
        Ok(Self {
            region_name,
            hash: get("hash")?.parse().map_err(|_| bad_task("hash is not a hash"))?,
            limit: get("limit")?.parse().map_err(|_| bad_task("limit is not a number"))?,
            size: detection_size(get(DETECTION_SIZE)?).map_err(bad_task)?,
            mask,
            local_contrast: params.get(LOCAL_CONTRAST).is_some_and(|v| v == "on"),
            region,
        })
    }

    /// The GPU detector has no local contrast option (a mask it applies: M1-16): such an image
    /// runs on the CPU, also in a GPU attempt, and the stage report says so.
    fn needs_cpu(&self) -> bool {
        self.local_contrast
    }

    /// The pinned photo, found by its content hash in the task's image list, decoded and checked
    /// against its region.
    fn decode(&self, env: &dyn TaskEnv, input: &TaskInput) -> Result<DecodedImage, TaskFailure> {
        let at = photo::locate(env, input, self.hash)?;
        let photo = at.pinned(self.hash, c01_ingest::MAX_FILE_BYTES);
        let image = photo::decoded_once(env, &photo, &c01_ingest::DECODE_LIMITS);
        let image = image.map_err(|e| match e {
            PhotoError::Failure(f) => f,
            PhotoError::Decode(e) => TaskFailure::Error {
                code: DECODE_REFUSED.into(),
                detail: format!("{} ({}): {e}", self.hash, parallaxcraft_image::DECODER_VERSION),
            },
        })?;
        if (image.width, image.height) != (self.region.width, self.region.height) {
            return Err(wrong_input("the decoded size is not the size of the region"));
        }
        Ok(image)
    }

    /// The device bytes of the detection of `image` on the GPU
    /// ([`parallaxcraft_features::gpu::device_bytes`]).
    fn device_bytes(&self, image: &DecodedImage) -> u64 {
        let reduction = self.size.reduction();
        parallaxcraft_features::gpu::device_bytes(
            image.width,
            image.height,
            samples_len(image),
            reduction,
            self.mask.is_some(),
        )
    }

    /// The feature set of the decoded image, on the device of `gpu` or on the CPU.
    fn extract(
        &self,
        env: &dyn TaskEnv,
        image: &DecodedImage,
        gpu: Option<&parallaxcraft_gpu::runner::Runner>,
        staged: Option<parallaxcraft_features::gpu::Staged>,
    ) -> Result<FeatureSet, TaskFailure> {
        let failure = |e| match e {
            parallaxcraft_features::FeatureError::Cancelled => TaskFailure::Cancelled,
            parallaxcraft_features::FeatureError::Gpu(e) => TaskFailure::from(e),
            e => wrong_input(e.to_string()),
        };
        let limit = FeatureLimit::Count(self.limit);
        let options =
            parallaxcraft_features::Options { mask: self.mask.as_ref(), local_contrast: self.local_contrast };
        let set = match gpu.filter(|_| !self.needs_cpu()) {
            Some(runner) => parallaxcraft_features::extract_gpu(
                runner,
                image,
                staged,
                self.hash,
                self.region_name,
                limit,
                self.size,
                &options,
                parallaxcraft_features::gpu::PASS_ITEMS,
                env.cancel(),
            )
            .map(|(set, _)| set)
            .map_err(failure),
            None => {
                let cancelled = || env.cancel().load(std::sync::atomic::Ordering::Relaxed);
                parallaxcraft_features::extract_with(
                    image,
                    self.hash,
                    self.region_name,
                    limit,
                    self.size,
                    &options,
                    &cancelled,
                )
                .map_err(failure)
            }
        }?;
        env.count(STAT_WORK_FEATURES, set.keypoints.len() as u64);
        Ok(set)
    }
}

impl TaskKind for PairsTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.pairs",
            version: pairs::KERNEL_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// From the images and the size of their global descriptors ([`pairs_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [product, global_names @ ..] = input.inputs.as_slice() else {
            return Err(bad_task("inputs: the inventory, then the global descriptors"));
        };
        let inventory = c01_ingest::read_inventory(env.store(), product)?;
        let excluded = ExcludedImages::of_settings(&input.params).map_err(bad_task)?;
        let mut used: Vec<&ImageRecord> = inventory.used(&excluded).collect();
        used.sort_by_key(|i| i.id);
        let pairing = match input.params.get("pairs") {
            None => Pairing::of(&input.params, PAIR_MODE_PARAM).map_err(bad_task)?,
            Some(text) => Pairing::List(pairs_of_text(text)?),
        };
        let globals = read_globals(env.store(), input, global_names)?;
        let mut list = pairing.select(&used, &globals.iter().map(|(i, (_, d))| (*i, d.clone())).collect());
        if let Some(report) = list.selection.as_mut() {
            report.descriptors =
                globals.iter().map(|(i, (g, _))| ImageDescriptor { image: *i, global: *g }).collect();
        }
        put(env, list.encode())
    }
}

/// The image pairs `a-b` of a parameter, split by spaces.
fn pairs_of_text(text: &str) -> Result<Vec<[ImageId; 2]>, TaskFailure> {
    let pair = |p: &str| {
        let (a, b) = p.split_once('-')?;
        Some([a.parse().ok()?, b.parse().ok()?])
    };
    let pairs: Option<Vec<[ImageId; 2]>> = text.split_whitespace().map(pair).collect();
    pairs.ok_or_else(|| bad_task("pairs is not a list of image id pairs"))
}

/// The images with their feature sets of the parameter [`FEATURES_PARAM`].
fn features_param(input: &TaskInput) -> Result<Vec<(ImageId, ContentHash)>, TaskFailure> {
    let read = |entry: &str| {
        let (i, f) = entry.split_once(':')?;
        Some((i.parse().ok()?, f.parse().ok()?))
    };
    param(input, FEATURES_PARAM)?
        .split_whitespace()
        .map(|e| read(e).ok_or_else(|| bad_task(format!("{FEATURES_PARAM}: {e:?} is not id:hash"))))
        .collect()
}

/// The global descriptors that a pairs task reads, by image: the parameter [`FEATURES_PARAM`]
/// names the feature set of each image, the header of a descriptor its feature set (images of
/// one source content share it). A descriptor of another method is a wrong input; one with no
/// components (too few features) gives its images none.
fn read_globals(
    store: &dyn ArtifactStore,
    input: &TaskInput,
    names: &[ContentHash],
) -> Result<BTreeMap<ImageId, (ContentHash, GlobalDescriptor)>, TaskFailure> {
    let mut out = BTreeMap::new();
    if names.is_empty() {
        return Ok(out);
    }
    let mut images_of: BTreeMap<ContentHash, Vec<ImageId>> = BTreeMap::new();
    for (id, features) in features_param(input)? {
        images_of.entry(features).or_default().push(id);
    }
    let method = global::Codebook::builtin().map_err(bad_task)?.method();
    for name in names {
        let set = GlobalSet::decode(&read_bytes(store, name)?, name, &BUDGET)
            .map_err(|e| content_error(name, e))?;
        if set.header.method != method {
            return Err(wrong_input(format!("{name}: a global descriptor of {}", set.header.method)));
        }
        let Some(descriptor) = GlobalDescriptor::new(set.values) else { continue };
        for id in images_of.get(&set.header.features).into_iter().flatten() {
            out.insert(*id, (*name, descriptor.clone()));
        }
    }
    Ok(out)
}

/// The proposing task's parameter of the parts: the image ids of a part split by commas,
/// the parts by spaces.
const PARTS_PARAM: &str = "parts";
/// The memory of the rescue tasks for each pair of a list they read or write whole: its text, the
/// pairs decoded, and the pairs tried by image.
const RESCUE_PAIR_BYTES: u64 = 128;

/// The memory of the proposing task of `images` images whose global descriptors have `components`
/// components, with `pairs` pairs tried and proposed: as the pair selection of as many images, and
/// the lists.
fn rescue_propose_memory(images: u64, components: u64, pairs: u64) -> u64 {
    pairs_memory(images, components, 0) + pairs * RESCUE_PAIR_BYTES
}

/// The memory of the cheap check of the rescue pass on a node: a task holds the strong locations of
/// the images its pairs name, whatever the size of the block, so the planner cuts its pairs by
/// [`RescueRoom::images`].
#[derive(Clone, Copy, Debug)]
struct RescueRoom {
    /// The strong locations of one image, at two key points each: a location has up to four, one for
    /// each orientation, but 1.1 on average (2,300 key points an image on gopro-415, pxc-ttlw).
    image: u64,
    /// What a task holds whatever its images: first the sets being read, one a thread, each with
    /// its file; when they are gone, the lists of the GPU search on the host.
    fixed: u64,
}

impl RescueRoom {
    /// For feature sets of at most `keypoints` key points, read on `threads` threads.
    fn new(keypoints: u64, threads: u32) -> Self {
        let read = u64::from(threads) * keypoints * 3 * SET_KEYPOINT_BYTES;
        Self {
            image: keypoints.min(2 * rescue::SUBSET) * SET_KEYPOINT_BYTES,
            fixed: MATCH_TASK_BASE + read.max(search_gpu::HOST_LIST_BYTES),
        }
    }

    /// The memory of a check of `pairs` pairs of `images` images.
    fn memory(&self, images: usize, pairs: usize) -> u64 {
        self.fixed + images as u64 * self.image + pairs as u64 * RESCUE_PAIR_BYTES
    }

    /// The most images of a check that `room` holds, with all the pairs a check may have.
    fn images(&self, room: Room) -> usize {
        let left = room.less(self.memory(0, rescue::CHECK_PAIRS)).memory;
        usize::try_from(left / self.image.max(1)).unwrap_or(usize::MAX)
    }
}

/// The artifact kind of [`Proposed`].
const PROPOSED_KIND: &str = "c02.rescue.proposed";
/// The artifact kind of [`Checked`].
const CHECKED_KIND: &str = "c02.rescue.checked";

/// The pairs between the parts to check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Proposed {
    /// The number of parts.
    parts: u32,
    /// Canonical pairs, ascending.
    pairs: Vec<[ImageId; 2]>,
}

/// The pairs of one cheap check that reach the fewest matches, with their matches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checked {
    passed: Vec<([ImageId; 2], u32)>,
}

/// The most proposals of one image: the parameter [`PAIR_RESCUE`].
fn rescue_budget(input: &TaskInput) -> Result<u32, TaskFailure> {
    param(input, PAIR_RESCUE)?.parse().map_err(|_| bad_task(format!("{PAIR_RESCUE} is not a whole number")))
}

impl TaskKind for RescueProposeTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.rescue.propose",
            version: rescue::KERNEL_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// Every CPU slot: nothing else of the stage runs beside it.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    /// The global descriptors and the lists of pairs ([`rescue_propose_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The first step of the rescue pass (sparse §5.3 "Rescue pass", `parallaxcraft_match::rescue`):
    /// the pairs between the parts to check, by similarity.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let (list, globals) =
            input.inputs.split_first().ok_or_else(|| bad_task("inputs: the pair list first"))?;
        let list = read_pairs(env.store(), list)?;
        let parts = param(input, PARTS_PARAM)?
            .split_whitespace()
            .map(|p| p.split(',').map(|i| i.parse().ok()).collect::<Option<Vec<ImageId>>>())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad_task(format!("{PARTS_PARAM} is not lists of image ids")))?;
        let descriptors: BTreeMap<ImageId, GlobalDescriptor> =
            read_globals(env.store(), input, globals)?.into_iter().map(|(i, (_, d))| (i, d)).collect();
        env.check_cancel()?;
        let searches = rescue::searches(&parts);
        let pairs = rescue::proposals(&parts, &descriptors, &list.pairs, rescue_budget(input)?, &searches);
        let parts = u32::try_from(parts.len()).map_err(|_| bad_task("more parts than image ids"))?;
        put_json(env.store(), env.scope(), PROPOSED_KIND, &Proposed { parts, pairs }, &Names::NONE)
    }
}

impl TaskKind for RescueCheckTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.rescue.check",
            version: rescue::KERNEL_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// Every CPU slot: the checks of a pass follow each other on a node.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    /// The strong locations of the images of its pairs, on both variants ([`RescueRoom`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The GPU variant: the search of the cheap check on the device, equal counts.
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(rescue::KERNEL_ID)
    }

    /// The cheap check of a run of proposals (sparse §5.3 "Cheap pair check").
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        use rayon::prelude::*;
        let proposed = pairs_of_text(param(input, "pairs")?)?;
        let strong: BTreeMap<ImageId, rescue::Strong> = features_param(input)?
            .par_iter()
            .map(|(id, f)| {
                env.check_cancel()?;
                Ok((*id, rescue::Strong::of(&read_features(env.store(), f, false)?)))
            })
            .collect::<Result<_, TaskFailure>>()?;
        let check_span =
            tracing::info_span!("rescue.check", gpu = input.on_gpu(), pairs = proposed.len()).entered();
        let missing = || bad_task("a pair names an image without its feature set");
        let mut passed: Vec<([ImageId; 2], u32)> = if input.on_gpu() {
            let place: BTreeMap<ImageId, usize> = strong.keys().enumerate().map(|(k, id)| (*id, k)).collect();
            let sets: Vec<&rescue::Strong> = strong.values().collect();
            let places: Vec<(usize, usize)> = proposed
                .iter()
                .map(|[a, b]| Some((*place.get(a)?, *place.get(b)?)))
                .collect::<Option<_>>()
                .ok_or_else(missing)?;
            let runner = env.gpu()?;
            let (found, _) = rescue::matches_gpu(&runner, &sets, &places, env.cancel())?;
            proposed.into_iter().zip(found).collect()
        } else {
            let cancelled = || env.cancel().load(std::sync::atomic::Ordering::Relaxed);
            proposed
                .par_iter()
                .map(|pair| {
                    let (a, b) = strong.get(&pair[0]).zip(strong.get(&pair[1])).ok_or_else(missing)?;
                    Ok((*pair, a.matches(b, &cancelled).ok_or(TaskFailure::Cancelled)?))
                })
                .collect::<Result<_, TaskFailure>>()?
        };
        drop(check_span);
        passed.retain(|(_, n)| *n >= rescue::MIN_MATCHES);
        put_json(env.store(), env.scope(), CHECKED_KIND, &Checked { passed }, &Names::NONE)
    }
}

impl TaskKind for RescueTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.rescue",
            version: rescue::KERNEL_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// The lists of pairs ([`RESCUE_PAIR_BYTES`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The last step of the rescue pass: the pair list of the pairs task with the pairs that the
    /// checks chose, and the report of the pass. It proposes only: matching and verification
    /// decide.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [list, proposed, checks @ ..] = input.inputs.as_slice() else {
            return Err(bad_task("inputs: the pair list, the proposals, then their checks"));
        };
        let mut list = read_pairs(env.store(), list)?;
        let proposed: Proposed = get_json(env.store(), proposed, PROPOSED_KIND)?;
        let mut passed = Vec::new();
        for check in checks {
            let checked: Checked = get_json(env.store(), check, CHECKED_KIND)?;
            passed.extend(checked.passed);
        }
        let added = rescue::chosen(&passed);
        let report = list.selection.get_or_insert_default();
        report.rescue = Some(RescueReport {
            budget: rescue_budget(input)?,
            parts: u64::from(proposed.parts),
            checked: proposed.pairs.len() as u64,
            added: added.clone(),
        });
        list.pairs.extend(added);
        list.pairs.sort_unstable();
        report.most_pairs = pairs::most_pairs(&list.pairs);
        put(env, list.encode())
    }
}

impl TaskKind for GlobalTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.global",
            version: global::KERNEL_VERSION,
            required: false,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// The sets of a batch run side by side on up to [`GROUP_THREADS`] CPU slots.
    fn resources(&self, items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        let threads = items.len().clamp(1, GROUP_THREADS) as u32;
        vec![Resources { cpu: threads, ..Resources::TASK_DEFAULT }]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The global descriptor of each feature set of the batch (sparse §5.3 "By similarity"):
    /// VLAD over the committed codebook; with too few descriptors, a descriptor with no
    /// components. Each set is an item whose input is the set and whose parameter is the method,
    /// so its descriptor does not depend on its batch.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        use rayon::prelude::*;
        let codebook = global::Codebook::builtin().map_err(bad_task)?;
        let method = codebook.method();
        let items = input.batch_items()?;
        let outputs = items
            .par_iter()
            .map(|item| {
                let [features] = item.inputs.as_slice() else {
                    return Err(bad_task("a set item has one input: the feature set"));
                };
                if item.spec.params.get(GLOBAL_METHOD_PARAM) != Some(&method) {
                    return Err(bad_task(format!("this version makes {method}")));
                }
                env.check_cancel()?;
                let set = read_features(env.store(), features, false)?;
                let values = global::vlad(codebook, &set.descriptors).map(|d| d.values).unwrap_or_default();
                let descriptors = set.descriptors.len() as u64;
                let header = GlobalHeader { features: *features, method: method.clone(), descriptors };
                Ok(Ok(encoded(GlobalSet { header, values }.encode())?))
            })
            .collect::<Result<Vec<_>, TaskFailure>>()?;
        put_packed(env, &input.items, outputs)
    }
}

impl TaskKind for MatchGroupTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.match.group",
            version: search::KERNEL_VERSION,
            required: false,
            input_errors: &[],
            variants: 1,
        }
    }

    /// The pairs of a group run side by side on up to [`GROUP_THREADS`] CPU slots.
    fn resources(&self, items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        let threads = items.len().clamp(1, GROUP_THREADS) as u32;
        vec![Resources { cpu: threads, ..Resources::TASK_DEFAULT }]
    }

    /// From the key points of its sets ([`match_group_memory`]), on both variants.
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The GPU variant's: the most its search holds on the device, from the key points of its
    /// sets ([`search_gpu::group_device_bytes`]), smaller or larger than the kernel's 256 MiB.
    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(GPU_MEMORY_PARAM)?.parse().ok()
    }

    /// The GPU variant (`search_gpu`, checked in the kernel table, equal results): the images
    /// of the group stay on the device for all their pairs.
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(search::KERNEL_ID)
    }

    /// Reads each feature set once, searches each pair, and publishes each pair's candidates.
    /// Each pair is an item whose inputs are its two feature sets (plans/fv/jobs.md §4.3 "Item
    /// keys inside batches"), and the output is the item manifest: a pair's candidates are the
    /// bytes a search of that pair alone gives, in any group and order.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        // The policy is in the key; the search of each pair, which it fixed, in the item's key.
        subset::Policy::parse(param(input, SEARCH_POLICY_PARAM)?).map_err(bad_task)?;
        let mut pairs = Vec::with_capacity(input.items.len());
        let mut kinds = Vec::with_capacity(input.items.len());
        let mut rules = Vec::with_capacity(input.items.len());
        for item in input.batch_items()? {
            let [a, b] = item.spec.inputs.as_slice() else {
                return Err(bad_task("a pair item has two inputs: its feature sets"));
            };
            let search =
                item.spec.params.get(SEARCH_PARAM).ok_or_else(|| bad_task("a pair item names no search"))?;
            kinds.push(subset::kind_of(search).map_err(bad_task)?);
            rules.push(subset::rule_of(search).map_err(bad_task)?);
            pairs.push((*a as usize, *b as usize));
        }
        use rayon::prelude::*;
        // Each set once, for all its pairs.
        let sets = input
            .inputs
            .par_iter()
            .map(|f| read_features(env.store(), f, false))
            .collect::<Result<Vec<_>, _>>()?;
        // A subset pair searches the strong subsets of its sets (each made once), whose
        // matches go back to the ids of the whole sets.
        let mut restricted: Vec<subset::Restricted> = Vec::new();
        let mut made: BTreeMap<(usize, bool), usize> = BTreeMap::new();
        let mut searched = pairs.clone();
        for ((i, j), kind) in searched.iter_mut().zip(&kinds) {
            let subset::Kind::Subset(rank) = kind else { continue };
            for k in [i, j] {
                let key = (*k, *rank == subset::Rank::Size);
                let at = *made.entry(key).or_insert_with(|| {
                    let set = &sets[*k];
                    let n = subset::subset_size(set.header.limit);
                    restricted.push(subset::restrict(set, &subset::strong_locations(set, n, *rank)));
                    restricted.len() - 1
                });
                *k = sets.len() + at;
            }
        }
        let refs: Vec<&FeatureSet> = sets.iter().chain(restricted.iter().map(|r| &r.set)).collect();
        // The shortlist search has a CPU form alone: a group planned for a node without a GPU
        // runs it on any node.
        let gpu = input.on_gpu() && !kinds.contains(&subset::Kind::Shortlist);
        let search_span = tracing::info_span!("search", gpu, pairs = pairs.len()).entered();
        let found: Vec<Vec<CandidateMatch>> = if gpu {
            // One rule for the group's pairs: the rule is a setting of the block.
            let rule = rules.first().copied().unwrap_or_default();
            if rules.iter().any(|r| *r != rule) {
                return Err(bad_task("the pairs of a match group have two match rules"));
            }
            let runner = env.gpu()?;
            search_gpu::search_pairs_by(&runner, &refs, &searched, rule, env.cancel())?.0
        } else {
            let cancelled = || env.cancel().load(std::sync::atomic::Ordering::Relaxed);
            // Each set of a shortlist pair hashed once for each key length of its pairs.
            let bits = |i: usize, j: usize| {
                shortlist::key_bits(refs[i].descriptors.len(), refs[j].descriptors.len())
            };
            let wanted: BTreeSet<(usize, usize)> = searched
                .iter()
                .zip(&kinds)
                .filter(|(_, kind)| **kind == subset::Kind::Shortlist)
                .flat_map(|(&(i, j), _)| [(i, bits(i, j)), (j, bits(i, j))])
                .collect();
            let hashed: BTreeMap<(usize, usize), shortlist::Hashed> = wanted
                .into_par_iter()
                .map(|(k, bits)| ((k, bits), shortlist::Hashed::of(refs[k], bits)))
                .collect();
            searched
                .par_iter()
                .zip(&rules)
                .map(|(&(i, j), rule)| {
                    let n = bits(i, j);
                    match (hashed.get(&(i, n)), hashed.get(&(j, n))) {
                        (Some(a), Some(b)) => {
                            shortlist::search_by((refs[i], a), (refs[j], b), *rule, &cancelled)
                        }
                        _ => search::search_by(refs[i], refs[j], search::Tiles::default(), *rule, &cancelled),
                    }
                })
                .collect::<Option<Vec<_>>>()
                .ok_or(TaskFailure::Cancelled)?
        };
        drop(search_span);
        let mut encoded = Vec::with_capacity(pairs.len());
        for ((((&(i, j), &(si, sj)), matches), kind), rule) in
            pairs.iter().zip(&searched).zip(found).zip(&kinds).zip(&rules)
        {
            let (fa, fb) = (input.inputs[i], input.inputs[j]);
            let (matches, search) = match kind {
                subset::Kind::ExactFull => (matches, search::SEARCH),
                subset::Kind::Shortlist => (matches, shortlist::SEARCH),
                subset::Kind::Subset(rank) => {
                    let (ra, rb) = (&restricted[si - sets.len()], &restricted[sj - sets.len()]);
                    let back = subset::back(matches, ra, rb)
                        .ok_or_else(|| bad_task("a subset match is out of range"))?;
                    (
                        back,
                        if *rank == subset::Rank::Size {
                            subset::SEARCH_SIZE
                        } else {
                            subset::SEARCH_RESPONSE
                        },
                    )
                }
            };
            let candidates = Candidates {
                header: CandidateHeader {
                    features_a: fa,
                    features_b: fb,
                    search: subset::with_rule(search, *rule),
                    method: kind_method("search"),
                    locations_a: refs[i].header.locations,
                    locations_b: refs[j].header.locations,
                },
                matches,
            };
            encoded.push(Ok(self::encoded(candidates.encode())?));
        }
        put_packed(env, &input.items, encoded)
    }
}

/// Checks that each candidate names key points of its locations.
fn check_references(c: &Candidates, a: &FeatureSet, b: &FeatureSet) -> Result<(), TaskFailure> {
    for m in &c.matches {
        let pa = a.keypoints.get(m.feature_a as usize);
        let pb = b.keypoints.get(m.feature_b as usize);
        if pa.is_none_or(|p| p.location != m.location_a) || pb.is_none_or(|p| p.location != m.location_b) {
            return Err(wrong_input("a candidate names a key point of another location"));
        }
    }
    Ok(())
}

impl TaskKind for VerifyTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.verify",
            version: verify::KERNEL_VERSION,
            required: false,
            input_errors: &[],
            variants: 1,
        }
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values(&[("verify", &verify::Settings::default())])
    }

    /// From the key points of its sets ([`verify_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The pairs of a batch run side by side on up to [`VERIFY_THREADS`] CPU slots.
    fn resources(&self, items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        let threads = items.len().clamp(1, VERIFY_THREADS) as u32;
        vec![Resources { cpu: threads, ..Resources::TASK_DEFAULT }]
    }

    /// Verifies the pairs of the batch side by side, each from its own inputs and parameters,
    /// so a pair's result does not depend on its batch. Each feature set is read once, for all
    /// its pairs: the pairs of one match group share their images. The pairs with the most
    /// candidates start first ([`heaviest_first`]).
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        use rayon::prelude::*;
        let items = input.batch_items()?;
        // Guided matching compares descriptors: only then are they read.
        let on = |item: &BatchItem<'_>| item.spec.params.get(GUIDED_MATCHING).is_some_and(|v| v == "on");
        let descriptors = items.iter().any(on);
        // The candidates come as themselves: the item output of the pair's match, bound by item,
        // so the pair's key does not depend on its match group.
        let mut pairs = Vec::with_capacity(items.len());
        for item in &items {
            let [fa, fb, cn] = item.inputs.as_slice() else {
                return Err(bad_task("a pair has three inputs: the feature sets of a and b, the candidates"));
            };
            pairs.push((item, fa, fb, cn));
        }
        let distinct: BTreeSet<ContentHash> = pairs.iter().flat_map(|(_, fa, fb, _)| [**fa, **fb]).collect();
        let sets: BTreeMap<ContentHash, FeatureSet> = distinct
            .into_par_iter()
            .map(|f| Ok((f, read_features(env.store(), &f, !descriptors)?)))
            .collect::<Result<_, TaskFailure>>()?;
        let candidates = pairs
            .par_iter()
            .map(|(_, _, _, cn)| {
                Candidates::decode(&read_bytes(env.store(), cn)?, cn, &BUDGET)
                    .map_err(|e| content_error(cn, e))
            })
            .collect::<Result<Vec<_>, TaskFailure>>()?;
        // The descriptor rows of each image a of a guided pair, made by its first pair that
        // searches and kept for the others: the pairs of a task share their image a.
        let rows: BTreeMap<ContentHash, OnceLock<Rows>> =
            pairs.iter().filter(|(item, ..)| on(item)).map(|(_, fa, ..)| (**fa, OnceLock::new())).collect();
        let order = heaviest_first(candidates.iter().map(|c| c.matches.len()));
        let encoded = in_order(&order, |at| {
            env.check_cancel()?;
            let ((item, fa, fb, cn), pair_candidates) = (pairs[at], &candidates[at]);
            let (Some(a), Some(b)) = (sets.get(fa), sets.get(fb)) else {
                return Err(bad_task("a pair has no feature set"));
            };
            let rows_a = rows.get(fa);
            let verified =
                verify_pair(&item.spec.params, (fa, a, rows_a), (fb, b), (cn, pair_candidates), env)?;
            Ok(Ok(self::encoded(verified.encode())?))
        })?;
        put_packed(env, &input.items, encoded)
    }
}

/// The places of `costs`, the largest cost first, then by place: the order in which a batch
/// starts its parts, so that the longest do not start last and leave the other threads idle at
/// its end (longest processing time first).
fn heaviest_first(costs: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut order: Vec<(usize, usize)> = costs.enumerate().collect();
    order.sort_by_key(|&(at, cost)| (std::cmp::Reverse(cost), at));
    order.into_iter().map(|(at, _)| at).collect()
}

/// `run` for each place of `order`, on the threads of the current pool: each thread takes the next
/// place of `order` when it is free. The results come by place. The first failure stops the
/// threads from taking more places and is returned.
fn in_order<T: Send>(
    order: &[usize],
    run: impl Fn(usize) -> Result<T, TaskFailure> + Sync,
) -> Result<Vec<T>, TaskFailure> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let threads = rayon::current_num_threads().clamp(1, order.len().max(1));
    let done = (0..threads)
        .into_par_iter()
        .map(|_| {
            let mut mine = Vec::new();
            while !failed.load(Ordering::Relaxed) {
                let Some(&at) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                match run(at) {
                    Ok(v) => mine.push((at, v)),
                    Err(e) => {
                        failed.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                }
            }
            Ok(mine)
        })
        .collect::<Result<Vec<_>, TaskFailure>>()?;
    let mut by_place: Vec<Option<T>> = std::iter::repeat_with(|| None).take(order.len()).collect();
    for (at, v) in done.into_iter().flatten() {
        if let Some(slot) = by_place.get_mut(at) {
            *slot = Some(v);
        }
    }
    by_place.into_iter().map(|v| v.ok_or_else(|| bad_task("a part of the batch did not run"))).collect()
}

/// One pair of a verification task: its two feature sets by name, its candidates, and its
/// parameters ([`Block::verify_params`]).
fn verify_pair(
    params: &BTreeMap<String, String>,
    (fa, a, rows_a): (&ContentHash, &FeatureSet, Option<&OnceLock<Rows>>),
    (fb, b): (&ContentHash, &FeatureSet),
    (cn, candidates): (&ContentHash, &Candidates),
    env: &dyn TaskEnv,
) -> Result<Verified, TaskFailure> {
    let start = |key: &str| params.get(key).ok_or_else(|| bad_task(format!("a pair has no {key}")));
    let (ta, tb) = (start("calibration_a")?, start("calibration_b")?);
    let cal = |t: &str| -> Result<Option<StartCalibration>, TaskFailure> {
        serde_json::from_str(t).map_err(|e| bad_task(format!("a calibration: {e}")))
    };
    let (ca, cb) = (cal(ta)?, cal(tb)?);
    let guided_on = params.get(GUIDED_MATCHING).is_some_and(|v| v == "on");
    if (candidates.header.features_a, candidates.header.features_b) != (*fa, *fb) {
        return Err(wrong_input("the candidates are not of these feature sets"));
    }
    check_references(candidates, a, b)?;
    for (c, s) in [(&ca, a), (&cb, b)] {
        if c.as_ref().is_some_and(|c| (c.width, c.height) != (s.header.width, s.header.height)) {
            return Err(wrong_input("a start calibration is not of its image's size"));
        }
    }
    let camera = |c: &Option<StartCalibration>| c.as_ref().and_then(verify::camera);
    let (camera_a, camera_b) = (camera(&ca), camera(&cb));
    let view_a = verify::View {
        camera: camera_a.as_ref(),
        points: &a.keypoints,
        width: a.header.width,
        height: a.header.height,
    };
    let view_b = verify::View {
        camera: camera_b.as_ref(),
        points: &b.keypoints,
        width: b.header.width,
        height: b.header.height,
    };
    // The seed of the pair's streams: derived from its candidates and starts, its key.
    let seed_hash =
        parallaxcraft_artifact::derive_hash(SEED_CONTEXT, &[cn.as_bytes(), ta.as_bytes(), tb.as_bytes()]);
    let mut seed = [0u8; 8];
    seed.copy_from_slice(&seed_hash.as_bytes()[..8]);
    let _verify = tracing::info_span!("verify", candidates = candidates.matches.len()).entered();
    let seed = u64::from_le_bytes(seed);
    let neighbours = match params.get(PAIR_FILTER).map(String::as_str) {
        None | Some("none") => false,
        Some("neighbours") => true,
        Some(other) => return Err(bad_task(format!("the pair filter {other:?}"))),
    };
    let cut = params.get(GEOMETRIC_CUT).is_none_or(|v| v == "on");
    let guided_tiles = params.get(GUIDED_SEARCH).is_some_and(|v| v == "tiles");
    let rule = subset::rule_of(&candidates.header.search).map_err(wrong_input)?;
    let settings = verify::Settings { cut, neighbours, guided_tiles, rule, ..verify::Settings::default() };
    // The pair filter (pxc-35qk) acts on the matches of each search apart.
    let side = |f: &FeatureSet| f64::from(f.header.width.max(f.header.height));
    let filtered = |m: &[CandidateMatch]| {
        if neighbours {
            parallaxcraft_match::neighbours::filter_matches(m, &a.keypoints, &b.keypoints, (side(a), side(b)))
        } else {
            m.to_vec()
        }
    };
    let mut candidate_matches = filtered(&candidates.matches);
    let (mut first, mut models) =
        verify::verify_models(&candidate_matches, &view_a, &view_b, seed, &settings);
    // A strong-subset search (trial T-MATCH-0) whose matches do not verify the pair falls
    // back to the full exact search of the pair, verified as any other; guided matching then
    // acts as on any pair. The output records the fallback.
    let mut fallback = None;
    if matches!(subset::kind_of(&candidates.header.search).map_err(wrong_input)?, subset::Kind::Subset(_))
        && !matches!(first.outcome, VerifyOutcome::Verified { .. })
    {
        if !guided_on {
            return Err(wrong_input("a subset search needs guided matching"));
        }
        let cancelled = || env.cancel().load(std::sync::atomic::Ordering::Relaxed);
        candidate_matches = filtered(
            &search::search_by(a, b, search::Tiles::default(), rule, &cancelled)
                .ok_or(TaskFailure::Cancelled)?,
        );
        (first, models) = verify::verify_models(&candidate_matches, &view_a, &view_b, seed, &settings);
        fallback = Some(subset::with_rule(search::SEARCH, rule));
    }
    // Guided matching (sparse §5.4 row "Guided matching"): a second search in the band of the
    // pair's model, verified again; the flags mark the inliers that the first search did not
    // propose.
    let (result, guided) = if guided_on {
        let cancelled = || env.cancel().load(std::sync::atomic::Ordering::Relaxed);
        // Made only when the tile search runs: for a verified pair.
        let searches = settings.guided_tiles && matches!(first.outcome, VerifyOutcome::Verified { .. });
        let rows_a = rows_a.filter(|_| searches).map(|r| r.get_or_init(|| Rows::of(a)));
        let g = parallaxcraft_match::guided::second_pass_with(
            &candidate_matches,
            (a, b),
            (&view_a, &view_b),
            first,
            models.as_ref(),
            seed,
            &settings,
            rows_a,
            &cancelled,
        )
        .ok_or(TaskFailure::Cancelled)?;
        (g.verification, g.guided)
    } else {
        (first, Vec::new())
    };
    let verified = Verified {
        header: VerifiedHeader {
            candidates: *cn,
            features_a: *fa,
            features_b: *fb,
            method: kind_method("verify"),
            calibration_a: ca,
            calibration_b: cb,
            usable: result.usable,
            outcome: result.outcome,
            fallback,
            pair_filter: neighbours,
            no_geometric_cut: !cut,
        },
        inliers: result.inliers,
        guided,
    };
    Ok(verified)
}

// ---------------------------------------------------------------------------------------------
// The calibration-start sequence (plans/fv/sparse.md §5.4 "Calibration-start sequence"): after
// the first verification, a focal-start task per sensor to search (generation `focal<r>-`), then
// the pairs that touch a sensor with a new start verified again (`reverify<r>-`), for at most
// [`FOCAL_ROUNDS`] rounds; each generation is behind the barrier of the one before.

/// The rounds of the sequence, at most (sparse §5.4, Proposal: 2).
const FOCAL_ROUNDS: u32 = 2;
/// The parameter of a focal-start task: its [`FocalPlan`] (canonical JSON).
const FOCAL_PARAM: &str = "focal";
const FOCAL_SEED_CONTEXT: &str = "parallaxcraft 2026-12 c02.focal seed";

/// One eligible pair of a focal-start task: both images on the sensor, or the other image on a
/// sensor with a usable start in the committed snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FocalPairPlan {
    a: ImageId,
    b: ImageId,
    /// Task inputs: the candidates of the pair, and the feature sets of a and b.
    candidates: u32,
    features: [u32; 2],
    /// The start of each side from the snapshot; none on the searched sensor.
    known: [Option<StartCalibration>; 2],
}

/// The plan of a focal-start task: the sensor, its stored size and circle (centre x, y and
/// radius), the models to test (the default first), why it is searched, and every eligible
/// pair; the task takes the K with the most candidates ([`focal::choose_pairs`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FocalPlan {
    sensor: SensorId,
    round: u32,
    width: u32,
    height: u32,
    circle: Option<[f64; 3]>,
    models: Vec<CameraModelKind>,
    why: String,
    pairs: Vec<FocalPairPlan>,
}

/// The memory of a focal-start task whose plan is `text` bytes of `pairs` pairs and which scores
/// the K pairs of `candidates` matches over feature sets of `keypoints` key points: the plan as
/// text and parsed, each pair's key and count, the K pairs' candidates read and decoded, and each
/// of their feature sets read whole and its key points decoded.
fn focal_memory<'a>(
    text: usize,
    pairs: usize,
    candidates: impl Iterator<Item = u64>,
    keypoints: impl Iterator<Item = &'a u64>,
) -> u64 {
    MATCH_TASK_BASE
        + text as u64 * 3
        + pairs as u64 * 32
        + candidates.map(|n| n * 2 * MATCH_BYTES).sum::<u64>()
        + keypoints.map(|n| n * (SET_KEYPOINT_BYTES + 28)).sum::<u64>()
}

impl TaskKind for FocalTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.focal",
            version: focal::KERNEL_VERSION,
            required: false,
            input_errors: &[],
            variants: 1,
        }
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values(&[("focal", &focal::FocalSettings::default())])
    }

    /// The fits of the candidates run side by side on up to [`GROUP_THREADS`] CPU slots; the
    /// result does not depend on the threads.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { cpu: GROUP_THREADS as u32, ..Resources::TASK_DEFAULT }]
    }

    /// From its plan and the K pairs it scores ([`focal_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    /// The search of section 5.1 on the K pairs: one start record of the sensor (a start, a
    /// weak start, "focal length not determined", or "no focal length", with the reason).
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let text = param(input, FOCAL_PARAM)?;
        let plan: FocalPlan =
            serde_json::from_str(text).map_err(|e| bad_task(format!("{FOCAL_PARAM}: {e}")))?;
        let at = |k: u32| {
            input
                .inputs
                .get(k as usize)
                .copied()
                .ok_or_else(|| bad_task("a focal pair names an input the task does not have"))
        };
        // The candidate count of every pair from its head; only the K pairs it scores are read
        // (pxc-3jn9: the floor of the task is those pairs, not every pair of the sensor).
        let mut keyed: Vec<((ImageId, ImageId), usize)> = Vec::with_capacity(plan.pairs.len());
        for p in &plan.pairs {
            env.check_cancel()?;
            let name = at(p.candidates)?;
            let head = env.store().head(&name, &BUDGET)?;
            CANDIDATES_SCHEMA.check_head(&head).map_err(|e| content_error(&name, e.into()))?;
            keyed.push(((p.a, p.b), head.entry(2).map_or(0, |e| e.element_count) as usize));
        }
        let chosen = focal::choose_pairs(&keyed, focal::PAIRS);
        let mut candidates: BTreeMap<usize, Candidates> = BTreeMap::new();
        for &k in &chosen {
            env.check_cancel()?;
            let p = &plan.pairs[k];
            let name = at(p.candidates)?;
            let c = Candidates::decode(&read_bytes(env.store(), &name)?, &name, &BUDGET)
                .map_err(|e| content_error(&name, e))?;
            if (c.header.features_a, c.header.features_b) != (at(p.features[0])?, at(p.features[1])?) {
                return Err(wrong_input("the candidates of a focal pair are not of its feature sets"));
            }
            candidates.insert(k, c);
        }
        let mut sets: BTreeMap<u32, FeatureSet> = BTreeMap::new();
        for &k in &chosen {
            for f in plan.pairs[k].features {
                if let std::collections::btree_map::Entry::Vacant(e) = sets.entry(f) {
                    env.check_cancel()?;
                    e.insert(read_features(env.store(), &at(f)?, true)?);
                }
            }
        }
        let cameras: Vec<[Option<parallaxcraft_camera::Camera>; 2]> = chosen
            .iter()
            .map(|&k| plan.pairs[k].known.map(|c| c.as_ref().and_then(verify::camera)))
            .collect();
        let mut pairs = Vec::with_capacity(chosen.len());
        for (&k, cams) in chosen.iter().zip(&cameras) {
            let p = &plan.pairs[k];
            let (Some(a), Some(b)) = (sets.get(&p.features[0]), sets.get(&p.features[1])) else { continue };
            check_references(&candidates[&k], a, b)?;
            let side = |n: usize| match (&p.known[n], &cams[n]) {
                (None, _) => Some(focal::Side::Searched),
                (Some(_), Some(c)) => Some(focal::Side::Known(c)),
                // A snapshot start that fails the camera's checks: the pair gives no score.
                (Some(_), None) => None,
            };
            let (Some(side_a), Some(side_b)) = (side(0), side(1)) else { continue };
            pairs.push(focal::FocalPair {
                candidates: &candidates[&k].matches,
                a: &a.keypoints,
                b: &b.keypoints,
                side_a,
                side_b,
                images: p.features,
            });
        }
        let mut parts: Vec<&[u8]> = vec![text.as_bytes()];
        parts.extend(input.inputs.iter().map(|h| h.as_bytes().as_slice()));
        let seed_hash = parallaxcraft_artifact::derive_hash(FOCAL_SEED_CONTEXT, &parts);
        let mut seed = [0u8; 8];
        seed.copy_from_slice(&seed_hash.as_bytes()[..8]);
        let search = focal::FocalSearch {
            width: plan.width,
            height: plan.height,
            circle: plan.circle.map(|[x, y, r]| ([x, y], r)),
            models: &plan.models,
            pairs: &pairs,
            seed: u64::from_le_bytes(seed),
        };
        let _focal = tracing::info_span!("focal", pairs = pairs.len()).entered();
        let result = focal::search(&search, &focal::FocalSettings::default());
        env.check_cancel()?;
        let state = match result.state {
            focal::FocalState::Start => FocalState::Start,
            focal::FocalState::Weak => FocalState::Weak,
            focal::FocalState::NotDetermined => FocalState::NotDetermined,
            focal::FocalState::NoFocalLength => FocalState::NoFocalLength,
        };
        let record = FocalStart {
            sensor: plan.sensor,
            round: plan.round,
            state,
            model: result.start.map_or_else(|| plan.models.first().copied().unwrap_or_default(), |c| c.model),
            terms: result.terms.filter(|_| state != FocalState::NoFocalLength),
            fov_deg: result.start.map(|c| c.fov_deg),
            score: result.start.map_or(0, |c| c.score),
            pairs_scored: result.start.map_or(0, |c| c.pairs),
            other: result.other.map(|c| FocalCandidate {
                model: c.model,
                fov_deg: c.fov_deg,
                score: c.score,
            }),
            why: plan.why,
            reason: result.reason,
        };
        put_json(env.store(), env.scope(), FOCAL_KIND, &record, &Names::NONE)
    }
}

/// The plan of the tracks task: the image table and every planned pair with its outcome
/// artifacts, as the task parameter `layout` (canonical JSON). The task fills in the counts,
/// the support, and the weak cuts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    images: Vec<TrackImage>,
    /// Every pair of the list: in the plan only; the tracks task reads them from the runs of
    /// its sort shards, so its parameter holds none (pxc-80g9).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pairs: Vec<PairRecord>,
    /// With the stationary filter on: the sensor of each image of the table (empty when off).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    sensors: Vec<SensorId>,
    /// The valid pixels of each image with a mask or an image circle (declared inputs of the
    /// task): the cells that count for its coverage, and with the mask for tie points, the
    /// pixels that its tie points may use.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    masks: BTreeMap<ImageId, ContentHash>,
    /// The mask for tie points acts.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    mask_tie_points: bool,
    /// The start records of the calibration-start sequence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    starts: Vec<FocalStart>,
    /// The hop limit of the critical links (sparse §5.4, at least 2).
    hop_limit: u32,
    /// The links that were critical in the view graph before the rescue pairs and the exact
    /// re-match: they stay critical, with that evidence, when the graph is classified again
    /// (sparse §5.3 "Rescue pass", by the rule of §5.5 "Verification again after a calibration
    /// change"). Empty when neither ran.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    held: Vec<HeldLink>,
}

/// A link held critical from the first view graph, with its evidence there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HeldLink {
    pair: [ImageId; 2],
    critical: Critical,
}

/// The hop limit of the critical links: a link outside the maximum-weight forest whose forest
/// path is longer closes only long loops and is critical (sparse §5.4 "Which links are
/// critical" step 4; the plan states at least 2, so that a triangle stays ordinary).
const HOP_LIMIT: u32 = graph::HOP_LIMIT;

impl TaskKind for TracksTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.tracks",
            // The kernel's version (in the product's method) and the join of runs (pxc-80g9).
            version: tracks::KERNEL_VERSION * 100 + 1,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values(&[("critical", &graph::CriticalSettings::default())])
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let layout: Layout =
            serde_json::from_str(param(input, "layout")?).map_err(|e| bad_task(format!("layout: {e}")))?;
        let declared: BTreeSet<&ContentHash> = input.inputs.iter().collect();
        let mut images = layout.images;
        // The valid pixels of the images with a mask or an image circle.
        let mut valid: BTreeMap<ImageId, parallaxcraft_image::mask::ValidMask> = BTreeMap::new();
        for (image, name) in &layout.masks {
            if !declared.contains(name) {
                return Err(bad_task("the layout names an input that is not declared"));
            }
            let mask = parallaxcraft_image::mask::ValidMask::decode(&read_bytes(env.store(), name)?)
                .map_err(|e| wrong_input(format!("the valid pixels {name}: {e}")))?;
            valid.insert(*image, mask);
        }
        // One image at a time, its header and key points only (the descriptors stay on disk): its
        // counts and coverage, and with the mask for tie points the locations on an excluded
        // pixel. No location point of every image is held through the join: its observations
        // take their positions after it, again one image at a time (pxc-3jn9).
        let tie_masks = layout.mask_tie_points;
        let mut excluded_at: Vec<Vec<bool>> = vec![Vec::new(); images.len()];
        for (image, out) in images.iter_mut().zip(&mut excluded_at) {
            env.check_cancel()?;
            match image.features {
                Some(f) if declared.contains(&f) => {
                    let set = read_points(env.store(), &f)?;
                    image.locations = set.header.locations;
                    image.keypoints = set.keypoints.len() as u32;
                    let mask = valid
                        .get(&image.image)
                        .filter(|m| (m.width(), m.height()) == (image.width, image.height));
                    image.low_coverage =
                        parallaxcraft_features::coverage(&set.keypoints, image.width, image.height, mask)
                            .low();
                    if let Some(mask) = valid.get(&image.image).filter(|_| tie_masks) {
                        *out = set
                            .location_points()
                            .iter()
                            .map(|p| {
                                let (x, y) = (f64::from(p.x).floor(), f64::from(p.y).floor());
                                x < 0.0 || y < 0.0 || !mask.get(x as u32, y as u32)
                            })
                            .collect();
                    }
                }
                Some(_) => return Err(bad_task("the layout names an input that is not declared")),
                None => {}
            }
        }
        // The runs of the sort shards, the last inputs, in list order: their pair records make
        // the pair list, filled from the verified pairs.
        let runs: usize =
            param(input, runs::RUNS_PARAM)?.parse().map_err(|_| bad_task("runs: not a count"))?;
        let run_names = input
            .inputs
            .len()
            .checked_sub(runs)
            .map(|at| &input.inputs[at..])
            .ok_or_else(|| bad_task("fewer inputs than runs"))?;
        let mut opened = Vec::with_capacity(runs);
        let mut pairs: Vec<PairRecord> = Vec::new();
        let mut searched: Vec<u32> = Vec::new();
        for name in run_names {
            env.check_cancel()?;
            let mut run = runs::Run::open(env.store(), name)?;
            if run.header.first as usize != pairs.len() {
                return Err(wrong_input(format!("{name}: the run does not continue the pair list")));
            }
            pairs.append(&mut run.header.pairs);
            searched.append(&mut run.header.searched);
            opened.push(run);
        }
        let index: BTreeMap<ImageId, u32> =
            images.iter().enumerate().map(|(i, im)| (im.image, i as u32)).collect();
        // The critical links (sparse §5.4 "Which links are critical") on the verified graph: a
        // critical link stays provisional with its graph evidence, and its matches join no
        // track; no pair is dropped. With the mask for tie points, a match with an observation
        // on an excluded pixel joins no track either.
        let verified: Vec<usize> =
            (0..pairs.len()).filter(|&n| pairs[n].state == PairState::Verified).collect();
        let mut ends = Vec::with_capacity(verified.len());
        for &n in &verified {
            let p = &pairs[n];
            let (Some(&a), Some(&b)) = (index.get(&p.a), index.get(&p.b)) else {
                return Err(bad_task("a pair names an image that is not in the table"));
            };
            ends.push((a, b));
        }
        let graph_pairs: Vec<tracks::VerifiedPair> = verified
            .iter()
            .zip(&ends)
            .map(|(&n, &(a, b))| tracks::VerifiedPair {
                a,
                b,
                inliers: pairs[n].inliers,
                searched: searched[n],
                matches: &[],
            })
            .collect();
        drop(valid);
        let excluded = |image: u32, location: u32| -> bool {
            excluded_at.get(image as usize).and_then(|l| l.get(location as usize)).copied().unwrap_or(false)
        };
        let locations: Vec<u32> = images.iter().map(|i| i.locations).collect();
        let settings = graph::CriticalSettings { hop_limit: layout.hop_limit, ..Default::default() };
        let classes = with_held(
            tracks::classify(images.len(), &graph_pairs, &settings),
            verified.iter().map(|&n| [pairs[n].a, pairs[n].b]),
            &layout.held,
        );
        let mut critical = vec![false; pairs.len()];
        for (&n, class) in verified.iter().zip(&classes) {
            critical[n] = class.is_some();
        }
        // One stream of every run in the quality order (sparse §5.4 "Out-of-core tracks"), less
        // the matches of provisional links and those on an excluded pixel.
        let mut masked = 0u64;
        let stream = tracks::merge(opened).filter(|r| match r {
            Ok(r) if critical.get(r.pair as usize).copied().unwrap_or(true) => false,
            Ok(r) => {
                let out = excluded(r.a, r.location_a) || excluded(r.b, r.location_b);
                masked += u64::from(out);
                !out
            }
            Err(_) => true,
        });
        let set = tracks::join(&locations, stream)?;
        let mut accepted: Vec<(usize, graph::Link)> = Vec::new();
        for (k, (&n, &critical)) in verified.iter().zip(&classes).enumerate() {
            if critical.is_some() {
                pairs[n].link = Some(LinkState::Provisional);
                pairs[n].critical = critical;
            } else {
                let (a, b) = ends[k];
                accepted.push((n, graph::Link { a, b, quality: searched[n] }));
            }
        }
        // The weak-cut class counts accepted links only.
        let links: Vec<graph::Link> = accepted.iter().map(|(_, l)| *l).collect();
        let cuts = graph::weak_cuts(images.len(), &links);
        let mut weak_cuts = Vec::with_capacity(cuts.len());
        for cut in &cuts {
            for &l in &cut.crossing {
                if let Some((n, _)) = accepted.get(l) {
                    pairs[*n].weak_cut = true;
                }
            }
            let id = |i: u32| images[i as usize].image;
            weak_cuts.push(WeakCut {
                edge: [id(cut.edge.0), id(cut.edge.1)],
                links: cut.crossing.len() as u32,
                side: cut.side.iter().map(|&i| id(i)).collect(),
            });
        }
        // The stationary candidates (sparse §5.4 row "Stationary tracks"): marked here, left out
        // of the selection and the orientation until its check after orientation keeps them.
        if !layout.sensors.is_empty() && layout.sensors.len() != images.len() {
            return Err(bad_task("the layout's sensors are not one per image"));
        }
        // The observations of the tracks, each at the place of its node; then their positions,
        // one image at a time (its key points read again, without the descriptors).
        let tracks::TrackSet { observations: held, spans, joined, rejected } = set;
        let mut first_node = Vec::with_capacity(locations.len());
        let mut nodes = 0u64;
        for &n in &locations {
            first_node.push(nodes);
            nodes += u64::from(n);
        }
        let mut place = vec![u32::MAX; nodes as usize];
        let mut observations = Vec::with_capacity(held.len());
        for (t, &(first, len)) in spans.iter().enumerate() {
            for &(image, location) in &held[first as usize..(first + len) as usize] {
                place[(first_node[image as usize] + u64::from(location)) as usize] =
                    observations.len() as u32;
                images[image as usize].tracks += 1;
                observations.push(Observation {
                    track: t as u32,
                    image,
                    location,
                    x: 0.0,
                    y: 0.0,
                    sigma: 0.0,
                });
            }
        }
        drop(held);
        for (i, image) in images.iter().enumerate() {
            let at = first_node[i] as usize..(first_node[i] + u64::from(locations[i])) as usize;
            if place[at.clone()].iter().all(|&k| k == u32::MAX) {
                continue;
            }
            env.check_cancel()?;
            let points = match image.features {
                Some(f) => read_points(env.store(), &f)?.location_points(),
                None => Vec::new(),
            };
            for (location, &k) in place[at].iter().enumerate() {
                if k == u32::MAX {
                    continue;
                }
                let p = points
                    .get(location)
                    .ok_or_else(|| wrong_input("a track names a location that is not in its feature set"))?;
                let o = &mut observations[k as usize];
                (o.x, o.y, o.sigma) = (p.x, p.y, p.sigma);
            }
        }
        drop(place);
        let stationary = if layout.sensors.is_empty() {
            Vec::new()
        } else {
            let flags = tracks::stationary(
                spans.iter().map(|&(first, len)| &observations[first as usize..(first + len) as usize]),
                |o| o.image,
                |o| Some([f64::from(o.x), f64::from(o.y)]),
                |i| layout.sensors.get(i as usize).map(|s| s.0),
            );
            if flags.iter().any(|f| *f) { flags } else { Vec::new() }
        };
        let result = Tracks {
            header: TracksHeader {
                method: kind_method("tracks"),
                images,
                pairs,
                weak_cuts,
                joined,
                rejected,
                masked,
                starts: layout.starts,
                tie_masks: if layout.mask_tie_points {
                    layout.masks.iter().map(|(i, m)| (*i, *m)).collect()
                } else {
                    Vec::new()
                },
            },
            observations,
            spans,
            stationary,
        };
        put(env, result.encode())
    }
}

/// The selection of a set of tracks (a pure function of the tracks and the limit).
pub fn selection_of(tracks_name: ContentHash, t: &Tracks, limit: u32) -> Selection {
    let images = &t.header.images;
    let index: BTreeMap<ImageId, u32> =
        images.iter().enumerate().map(|(i, im)| (im.image, i as u32)).collect();
    // The image of every observation in one list, which each track's info borrows.
    let observed: Vec<u32> = t.observations.iter().map(|o| o.image).collect();
    let mut at: Vec<(f32, f32, u32, u32)> = Vec::new();
    let infos: Vec<select::TrackInfo<'_>> = t
        .spans
        .iter()
        .map(|&(first, len)| {
            let span = first as usize..(first + len) as usize;
            at.clear();
            at.extend(t.observations[span.clone()].iter().map(|o| {
                let im = &images[o.image as usize];
                (o.x, o.y, im.width, im.height)
            }));
            select::TrackInfo { images: &observed[span], spread: select::spread_score(&at) }
        })
        .collect();
    let sides: Vec<Vec<u32>> = t
        .header
        .weak_cuts
        .iter()
        .map(|c| {
            let mut s: Vec<u32> = c.side.iter().filter_map(|id| index.get(id).copied()).collect();
            s.sort_unstable();
            s
        })
        .collect();
    let chosen = select::select(&infos, images.len(), &sides, limit, &t.stationary);
    let kept = chosen.kept.iter().filter(|k| **k).count() as u64;
    let weak_cut_tracks = chosen.weak_cut.iter().filter(|k| **k).count() as u64;
    let per_image = images
        .iter()
        .enumerate()
        .map(|(i, im)| {
            let kept = chosen.per_image[i];
            ImageSelection {
                image: im.image,
                tracks: chosen.tracks_per_image[i],
                kept,
                surplus: if limit == 0 { 0 } else { kept.saturating_sub(limit) },
                below_limit: limit > 0 && kept < limit,
            }
        })
        .collect();
    Selection {
        header: SelectionHeader {
            tracks: tracks_name,
            method: kind_method("select"),
            limit,
            kept,
            weak_cut_tracks,
            images: per_image,
        },
        selected: chosen.kept,
    }
}

impl TaskKind for SelectTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c02.select",
            version: select::KERNEL_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        runs::declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [tracks_name] = input.inputs.as_slice() else {
            return Err(bad_task("one input: the tracks"));
        };
        let limit = tie_point_limit(param(input, TIE_POINT_LIMIT)?).map_err(bad_task)?;
        let t = read_tracks(env.store(), tracks_name)?;
        let selection = selection_of(*tracks_name, &t, limit);
        env.count(STAT_WORK_TIE_POINTS, selection.header.kept);
        put(env, selection.encode())
    }
}

// ---------------------------------------------------------------------------------------------
// The package.

/// The block as the stage sees it: the eligible images by id that the user did not exclude,
/// with the limit of each.
struct Block {
    inventory: Inventory,
    size: DetectionSize,
    excluded: ExcludedImages,
    feature_limit: FeatureLimit,
    tie_point_limit: u32,
    /// The pair selection, with the pairs of `pair_selection = "list"` (in file order, by id).
    pairing: Pairing,
    /// The switches of M1-04 (crate::workflow): guided matching, the stationary candidates, the
    /// local contrast option, and the masks for key points and for tie points.
    guided: bool,
    stationary: bool,
    local_contrast: bool,
    mask_keypoints: bool,
    mask_tie_points: bool,
    /// The search policy of the match groups (production: [`subset::Policy::production`] by what
    /// the node offers; another only through [`TRIAL_SEARCH_POLICY_ENV`], a subset policy only with
    /// guided matching on).
    search_policy: subset::Policy,
    /// How pairs are matched, filtered and searched (production: [`Method::default`]; the
    /// others only through [`TRIAL_MATCH_METHOD_ENV`]).
    method: Method,
    /// The most proposals of one image in the rescue pass (`pair_rescue`); 0: no such pass.
    rescue: u32,
}

impl Block {
    /// The parameters of a verification: the two starts, guided matching when it is on
    /// (absent when off, so the keys of the first matching stay), the pair filter and the
    /// geometric cut.
    fn verify_params(&self, calibration_a: String, calibration_b: String) -> BTreeMap<String, String> {
        let mut params = BTreeMap::from([
            ("calibration_a".to_string(), calibration_a),
            ("calibration_b".to_string(), calibration_b),
            (PAIR_FILTER.to_string(), if self.method.neighbours { "neighbours" } else { "none" }.to_string()),
            (GEOMETRIC_CUT.to_string(), if self.method.cut { "on" } else { "off" }.to_string()),
            (GUIDED_SEARCH.to_string(), if self.method.guided_tiles { "tiles" } else { "band" }.to_string()),
        ]);
        if self.guided {
            params.insert(GUIDED_MATCHING.to_string(), "on".to_string());
        }
        params
    }
}

/// A step setting, checked against its spec, or its default.
fn choice(settings: &BTreeMap<String, String>, key: &str) -> Result<String, StageError> {
    let spec =
        INFO.param(key).ok_or_else(|| StageError::Invalid(format!("the match step declares no {key}")))?;
    match settings.get(key) {
        Some(t) => spec.check(t).map_err(StageError::Invalid),
        None => Ok(spec.default.to_string()),
    }
}

/// An on/off step setting, checked against its spec, or its default.
fn switch(settings: &BTreeMap<String, String>, key: &str) -> Result<bool, StageError> {
    Ok(choice(settings, key)? == "on")
}

impl Block {
    fn read(inputs: &StageInputs<'_>) -> Result<Self, StageError> {
        let product = inputs
            .reads
            .get("c01")
            .ok_or_else(|| StageError::Invalid("the inventory (c01) is not bound".into()))?;
        let inventory = c01_ingest::read_inventory(inputs.store, product)?;
        let (size, feature_limit, tie_point_limit) = limits(inputs.settings)?;
        let pairing = match Pairing::of(inputs.settings, PAIR_SELECTION).map_err(StageError::Invalid)? {
            Pairing::List(_) => {
                let path = inputs.settings.get(PAIRS_FILE).ok_or_else(|| {
                    StageError::Invalid(format!("{PAIR_SELECTION} = \"list\" needs {PAIRS_FILE}"))
                })?;
                Pairing::List(pairs_of_file(Path::new(path), &inventory)?)
            }
            other => other,
        };
        let excluded = ExcludedImages::of_settings(inputs.settings).map_err(StageError::Invalid)?;
        let pairing = pairing.for_block(inventory.used(&excluded).count());
        let on = |key: &str| switch(inputs.settings, key);
        let guided = on(GUIDED_MATCHING)?;
        let search_policy = match std::env::var(TRIAL_SEARCH_POLICY_ENV) {
            Ok(text) => Some(subset::Policy::parse(&text).map_err(StageError::Invalid)?),
            Err(_) => None,
        }
        .filter(|p| guided || !matches!(p, subset::Policy::Subset(_)))
        .unwrap_or(subset::Policy::production(inputs.budget.gpu > 0));
        let method = match std::env::var(TRIAL_MATCH_METHOD_ENV) {
            Ok(text) => Method::trial(&text).map_err(StageError::Invalid)?,
            Err(_) => Method::default(),
        };
        Ok(Self {
            search_policy,
            method,
            rescue: choice(inputs.settings, PAIR_RESCUE)?
                .parse()
                .map_err(|_| StageError::Invalid(format!("{PAIR_RESCUE} is not a whole number")))?,
            inventory,
            excluded,
            size,
            feature_limit,
            tie_point_limit,
            pairing,
            guided,
            stationary: on(STATIONARY_FILTER)?,
            local_contrast: on(LOCAL_CONTRAST)?,
            mask_keypoints: on(MASK_KEYPOINTS)?,
            mask_tie_points: on(MASK_TIE_POINTS)?,
        })
    }

    fn images(&self) -> Vec<&ImageRecord> {
        let mut images: Vec<&ImageRecord> = self.inventory.used(&self.excluded).collect();
        images.sort_by_key(|i| i.id);
        images
    }

    fn limit_of(&self, image: &ImageRecord) -> u64 {
        self.feature_limit.of(image.content.width, image.content.height)
    }

    /// The parameters of the pairs task: the listed pairs or the selective mode with its
    /// settings (none for all pairs), and the exclusion only when there is one, so that a block
    /// with none keeps its task keys.
    fn pairs_params(&self) -> BTreeMap<String, String> {
        let mut params = self.pairing.params();
        if !self.excluded.is_empty() {
            params.insert(EXCLUDED_IMAGES_KEY.to_string(), self.excluded.to_text());
        }
        params
    }
}

fn task_named<'a>(inputs: &'a StageInputs<'_>, name: &str) -> Option<&'a TaskOutcome> {
    inputs.tasks.iter().find(|t| t.name == name)
}

/// The task whose name starts with `prefix` that owns `item` (a half of a split batch too).
fn owner<'a>(inputs: &'a StageInputs<'_>, prefix: &str, item: &str) -> Option<&'a TaskOutcome> {
    inputs.tasks.iter().find(|t| t.name.starts_with(prefix) && t.items.iter().any(|i| i == item))
}

/// The item result of `item` among the batches whose names start with `prefix`.
fn item_of(inputs: &StageInputs<'_>, prefix: &str, item: &str) -> Result<ContentHash, String> {
    owner(inputs, prefix, item).ok_or_else(|| "not_planned".to_string())?.item(item)
}

/// A pair to match: its images, their feature sets, and the parameters of its verification.
type ToMatch = (ImageId, ImageId, ContentHash, ContentHash, BTreeMap<String, String>, String);

/// The key parameter of a match group: the search policy ([`subset::Policy::text`]).
const SEARCH_POLICY_PARAM: &str = "search_policy";
/// The key parameter of a pair item of a match group: its search ([`subset::Policy::search_of`]).
const SEARCH_PARAM: &str = "search";
/// The environment variable of the internal trial T-MATCH-0 (M1-16): another search policy than
/// the node's default ([`subset::Policy::text`]). A subset policy acts only with guided matching
/// on. It is in the keys through the policy; production runs never set it.
pub const TRIAL_SEARCH_POLICY_ENV: &str = "PXC_TRIAL_SEARCH_POLICY";

/// The parameter of a verification with its pair filter: `neighbours` or `none` ([`Method`]).
const PAIR_FILTER: &str = "pair_filter";
/// The parameter of a verification with its geometric cut: `on` or `off` ([`Method`]).
const GEOMETRIC_CUT: &str = "geometric_cut";
/// The parameter of a verification with its guided search: `tiles` or `band` ([`Method`]).
const GUIDED_SEARCH: &str = "guided_search";

/// The environment variable of the internal trial of [`Method`]: `key=value` split by commas
/// (`match_rule=mutual,guided_search=band`), each changing one value of the default. It is in
/// the keys through the search of a pair item and the parameters of a verification; production
/// runs never set it.
pub const TRIAL_MATCH_METHOD_ENV: &str = "PXC_TRIAL_MATCH_METHOD";

/// How a pair is matched, filtered and searched (pxc-35qk; plans/settings.md C2 row "How
/// matching joins its two directions"): method values with measured defaults, not step
/// settings, as the reference app offers no such choice (owner, 2026-12-12: no invented
/// settings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Method {
    /// How a pair's matches come from the two directions of the search: `either_way`, the
    /// union of the two one-way matchings, each with its own ratio test, a location chosen
    /// twice in one direction matched by neither; or `mutual`, the mutual nearest neighbours
    /// that pass the ratio test both ways.
    rule: search::Rule,
    /// The pair filter (`neighbours`, else `none`): before each verification a pair's matches,
    /// and its guided matches apart, keep only those whose nearest matches in one image are
    /// also near them in the other.
    neighbours: bool,
    /// The geometric cut (`on`): a verified pair keeps the inliers of its two-view model only;
    /// `off`, it keeps every match it verified with, the outliers left to orientation's tests
    /// per point.
    cut: bool,
    /// The guided search (`tiles`): each location searched in the tiles around the place the
    /// motion of its nearest first matches carries it to; `band`, in the band of the pair's
    /// two-view model.
    guided_tiles: bool,
}

impl Default for Method {
    /// The values measured on phone-28 and the M1 gate (pxc-35qk).
    fn default() -> Self {
        Self { rule: search::Rule::EitherWay, neighbours: true, cut: false, guided_tiles: true }
    }
}

impl Method {
    /// The default with the values of `text` ([`TRIAL_MATCH_METHOD_ENV`]) changed.
    fn trial(text: &str) -> Result<Self, String> {
        let mut method = Self::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let bad = || format!("{TRIAL_MATCH_METHOD_ENV}: {part:?} is not one of the method's values");
            let (key, value) = part.split_once('=').ok_or_else(bad)?;
            let pick = |yes: &str, no: &str| match value {
                v if v == yes => Ok(true),
                v if v == no => Ok(false),
                _ => Err(bad()),
            };
            match key {
                "match_rule" => method.rule = search::Rule::parse(value).map_err(|_| bad())?,
                PAIR_FILTER => method.neighbours = pick("neighbours", "none")?,
                GEOMETRIC_CUT => method.cut = pick("on", "off")?,
                GUIDED_SEARCH => method.guided_tiles = pick("tiles", "band")?,
                _ => return Err(bad()),
            }
        }
        Ok(method)
    }
}

/// The names of the rescue pass's tasks: the proposals, each check (with its number), and the
/// choice, which gives the pair list.
const RESCUE_PROPOSE_NAME: &str = "rescue-propose";
const RESCUE_CHECK_PREFIX: &str = "rescue-check-";
const RESCUE_NAME: &str = "rescue";

/// The item spec of a pair of a match group: its two feature sets and its search.
fn pair_item(inputs: Vec<u32>, search: &str) -> ItemSpec {
    ItemSpec {
        inputs,
        params: BTreeMap::from([(SEARCH_PARAM.to_string(), search.to_string())]),
        access: BTreeMap::new(),
    }
}

/// The device and memory bytes of one key point of a feature set (descriptor, norm, location).
const FEATURE_BYTES: u64 = DESCRIPTOR_LEN as u64 + 8;

/// The match groups of `pairs` (in list order): consecutive runs of at most [`GROUP_PAIRS`]
/// pairs whose distinct images hold at most [`GROUP_FEATURE_BYTES`] by `bytes` (a pair whose two
/// images alone are more is a group of its own). Pairs in list order share their first image,
/// so a group loads each image about once.
fn match_groups(pairs: &[[ImageId; 2]], bytes: impl Fn(ImageId) -> u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut images: BTreeSet<ImageId> = BTreeSet::new();
    let mut held = 0u64;
    for (k, pair) in pairs.iter().enumerate() {
        // Canonical pairs: a < b.
        let new: u64 = pair.iter().filter(|i| !images.contains(i)).map(|&i| bytes(i)).sum();
        if k > start && (k - start >= GROUP_PAIRS || held.saturating_add(new) > GROUP_FEATURE_BYTES) {
            out.push(start..k);
            start = k;
            images.clear();
            held = 0;
        }
        for &i in pair {
            if images.insert(i) {
                held = held.saturating_add(bytes(i));
            }
        }
    }
    if start < pairs.len() {
        out.push(start..pairs.len());
    }
    out
}

fn pair_name(kind: &str, a: ImageId, b: ImageId) -> String {
    format!("{kind}-{a}-{b}")
}

/// The batches whose names start with `prefix`, by each item they own (the parts of a split
/// batch too).
fn owners<'a>(inputs: &'a StageInputs<'_>, prefix: &str) -> BTreeMap<&'a str, &'a TaskOutcome> {
    let tasks = inputs.tasks.iter().filter(|t| t.name.starts_with(prefix));
    tasks.flat_map(|t| t.items.iter().map(move |i| (i.as_str(), t))).collect()
}

/// The candidates of each matched pair: the item output of its match group.
fn candidates_of(inputs: &StageInputs<'_>, list: &PairList) -> BTreeMap<[ImageId; 2], ContentHash> {
    let group_of = owners(inputs, "matches-");
    list.pairs
        .iter()
        .filter_map(|&[a, b]| {
            let item = format!("{a}-{b}");
            group_of.get(item.as_str()).and_then(|t| t.item(&item).ok()).map(|c| ([a, b], c))
        })
        .collect()
}

/// The verifications of each pair so far: an exact re-match with a result first (M2-10), then
/// those of the last round of the calibration-start sequence, the first verification last.
struct Verifications<'a> {
    rematched: BTreeMap<&'a str, &'a TaskOutcome>,
    rounds: Vec<BTreeMap<&'a str, &'a TaskOutcome>>,
}

impl<'a> Verifications<'a> {
    fn of(inputs: &'a StageInputs<'_>) -> Self {
        let again = (1..=FOCAL_ROUNDS).rev().map(|round| owners(inputs, &format!("reverify{round}-")));
        Self {
            rematched: owners(inputs, &format!("{}-", REMATCH.verify)),
            rounds: again.chain([owners(inputs, "verify-")]).collect(),
        }
    }

    /// The result of the latest verification of a pair, or why there is none.
    fn latest(&self, a: ImageId, b: ImageId) -> Result<ContentHash, String> {
        self.latest_of(a, b).map(|(v, _)| v)
    }

    /// The latest verification of a pair, and whether it is an exact re-match. A re-match that
    /// ended with no result (skipped) leaves the first result (sparse §5.4 "Where each trigger of
    /// the exact fallback acts").
    fn latest_of(&self, a: ImageId, b: ImageId) -> Result<(ContentHash, bool), String> {
        let pair = format!("{a}-{b}");
        if let Some(Ok(v)) = self.rematched.get(pair.as_str()).map(|t| t.item(&pair)) {
            return Ok((v, true));
        }
        self.first(a, b).map(|v| (v, false))
    }

    /// The latest verification of a pair before the exact re-match.
    fn first(&self, a: ImageId, b: ImageId) -> Result<ContentHash, String> {
        let pair = format!("{a}-{b}");
        let task = self.rounds.iter().find_map(|round| round.get(pair.as_str()));
        task.ok_or_else(|| "not_planned".to_string())?.item(&pair)
    }
}

/// A generation of match groups and their verifications: the names of its tasks, and whether
/// its pairs take the full exact search whatever the search policy (the exact re-match).
#[derive(Clone, Copy, Debug)]
struct Generation {
    groups: &'static str,
    verify: &'static str,
    exact: bool,
}

/// The first matching, of the pair list and the rescue pairs.
const FIRST: Generation = Generation { groups: "matches", verify: "verify", exact: false };
/// The exact re-match of critical pairs (plans/fv/jobs.md §4.4 row "Rescue and exact re-match";
/// sparse §5.4): a new generation behind the barrier of the first, never an edit of its results.
const REMATCH: Generation = Generation { groups: "rematch", verify: "rematchverify", exact: true };

/// The most pairs of one verification task (plans/fv/jobs.md §4.4 "Match and verify"). A pair
/// takes about 20 ms at detection size 1/4 (pxc-f246) and more at full size, less than the job
/// system takes to start and settle a task (1.0 s a task of sixteen on gopro-415: pxc-q6v8), so
/// a task verifies the pairs of one whole match group, side by side on [`GROUP_THREADS`] slots.
pub const VERIFY_PAIRS: usize = GROUP_PAIRS;

/// The candidates of a pair to verify: committed, or the pair's item of a match group of the
/// same plan.
enum CandidatesOf<'a> {
    Committed(ContentHash),
    Group(&'a str),
}

/// A pair to verify: its images, their feature sets, its candidates, and its parameters.
struct ToVerify<'a> {
    pair: [ImageId; 2],
    features: [ContentHash; 2],
    candidates: CandidatesOf<'a>,
    params: BTreeMap<String, String>,
}

/// A verification task (`prefix`: of which round), named by its first pair: each pair is an item
/// whose inputs are its two feature sets and its candidates. `keypoints` has the count of each
/// feature set, for the task's memory.
/// The pairs whose candidates another committed group holds (an item hit binds them), and the
/// others, each in list order.
fn reused_or_computed(inputs: &StageInputs<'_>, to_match: Vec<ToMatch>) -> (Vec<ToMatch>, Vec<ToMatch>) {
    to_match
        .into_iter()
        .partition(|p| inputs.items.reusable(&MATCH_GROUP, &pair_item(vec![0, 1], &p.5), &[p.2, p.3]))
}

/// The verifications of the pairs whose candidates a group of this job holds (the second step
/// of round 2, [`MatchPackage::plan_pairs`]), from those candidates: a pair that another batch
/// verified with these candidates and starts is alone, so that the lookup binds its
/// verification; the others go in runs of up to [`VERIFY_PAIRS`], in list order. A pair that
/// its group has no candidates for (an item error) is verified alone from the group's item, as
/// in a round of one step.
fn bound_verifications<'a>(
    inputs: &StageInputs<'_>,
    held: &BTreeMap<&'a str, &'a TaskOutcome>,
    bound: Vec<ToMatch>,
) -> Result<Vec<PlannedTask>, StageError> {
    let keypoints = keypoints_of(inputs, bound.iter().flat_map(|p| [p.2, p.3]))?;
    let (mut alone, mut runs) = (Vec::new(), Vec::new());
    for (a, b, fa, fb, params, _) in bound {
        let item = format!("{a}-{b}");
        let Some(group) = held.get(item.as_str()) else { continue };
        let (pair, features) = ([a, b], [fa, fb]);
        match group.item(&item) {
            Ok(cn) => {
                let spec = ItemSpec { params: params.clone(), ..ItemSpec::default() };
                let reused = inputs.items.reusable(&VERIFY, &spec, &[fa, fb, cn]);
                let p = ToVerify { pair, features, candidates: CandidatesOf::Committed(cn), params };
                if reused { alone.push(p) } else { runs.push(p) }
            }
            Err(_) => alone.push(ToVerify {
                pair,
                features,
                candidates: CandidatesOf::Group(group.name.as_str()),
                params,
            }),
        }
    }
    let mut tasks: Vec<PlannedTask> =
        alone.into_iter().filter_map(|p| verify_task("verify", vec![p], &keypoints)).collect();
    let mut runs = runs.into_iter().peekable();
    while runs.peek().is_some() {
        tasks.extend(verify_task("verify", runs.by_ref().take(VERIFY_PAIRS).collect(), &keypoints));
    }
    Ok(tasks)
}

fn verify_task(
    prefix: &str,
    pairs: Vec<ToVerify<'_>>,
    keypoints: &BTreeMap<ContentHash, u64>,
) -> Option<PlannedTask> {
    let [a, b] = pairs.first()?.pair;
    let count = |f: &ContentHash| keypoints.get(f).copied().unwrap_or(0);
    let distinct: BTreeSet<ContentHash> = pairs.iter().flat_map(|p| p.features).collect();
    let sets: Vec<u64> = distinct.iter().map(count).collect();
    let ends: Vec<[u64; 2]> = pairs.iter().map(|p| p.features.map(|f| count(&f))).collect();
    let on = |p: &&ToVerify<'_>| p.params.get(GUIDED_MATCHING).is_some_and(|v| v == "on");
    let guided = pairs.iter().any(|p| on(&p));
    let images_a: BTreeSet<ContentHash> = pairs.iter().filter(on).map(|p| p.features[0]).collect();
    let memory = verify_memory(&sets, &ends, guided, images_a.iter().map(count).sum());
    let mut inputs: Vec<ContentHash> = Vec::new();
    let mut position = |h: ContentHash| match inputs.iter().position(|g| *g == h) {
        Some(at) => at,
        None => {
            inputs.push(h);
            inputs.len() - 1
        }
    };
    // The items of the match groups come after the inputs known now.
    let mut after_items: Vec<(String, String)> = Vec::new();
    let placed: Vec<_> = pairs
        .iter()
        .map(|p| {
            let [fa, fb] = p.features.map(&mut position);
            let candidates = match p.candidates {
                CandidatesOf::Committed(c) => Ok(position(c)),
                CandidatesOf::Group(group) => {
                    after_items.push((group.to_string(), format!("{}-{}", p.pair[0], p.pair[1])));
                    Err(after_items.len() - 1)
                }
            };
            (fa, fb, candidates)
        })
        .collect();
    let known = inputs.len();
    let items = pairs.iter().map(|p| format!("{}-{}", p.pair[0], p.pair[1])).collect();
    let item_specs = pairs
        .into_iter()
        .zip(placed)
        .map(|(p, (fa, fb, candidates))| {
            let candidates = candidates.unwrap_or_else(|k| known + k);
            ItemSpec {
                inputs: [fa, fb, candidates].map(|at| at as u32).to_vec(),
                params: p.params,
                access: BTreeMap::new(),
            }
        })
        .collect();
    Some(PlannedTask {
        name: pair_name(prefix, a, b),
        kind: &VERIFY,
        items,
        item_specs,
        inputs,
        after: vec![],
        after_items,
        params: BTreeMap::from([(runs::PARAM_MEMORY.to_string(), memory.to_string())]),
    })
}

/// The models a focal-start search tests: the sensor's model first (it keeps a tie), and the
/// other unless the user or a full metadata calibration set the model (sparse §5.1 "Frame or
/// fisheye for wide lenses").
fn models_to_search(record: &c01_ingest::SensorRecord) -> Vec<CameraModelKind> {
    let first = record.sensor.model;
    let other = match first {
        CameraModelKind::Frame => CameraModelKind::Fisheye,
        CameraModelKind::Fisheye => CameraModelKind::Frame,
    };
    if matches!(record.sensor.start_source, StartSource::User | StartSource::MetadataCalibration) {
        vec![first]
    } else {
        vec![first, other]
    }
}

/// The committed snapshot of the starts: the start records of the rounds so far, and the
/// sensors marked for the search with why (step 2).
struct Starts {
    records: BTreeMap<SensorId, FocalStart>,
    marked: BTreeMap<SensorId, String>,
}

/// Why a sensor with no focal length is searched.
const WHY_NO_FOCAL: &str = "no_focal_length";
/// Why a sensor with a metadata start is searched: none of its pairs verified with it.
const WHY_NOT_VERIFIED: &str = "metadata_start_not_verified";

impl Starts {
    fn read(
        inputs: &StageInputs<'_>,
        block: &Block,
        list: &PairList,
        candidates: &BTreeMap<[ImageId; 2], ContentHash>,
    ) -> Result<Self, StageError> {
        let mut records = BTreeMap::new();
        for t in inputs.tasks.iter().filter(|t| t.name.starts_with("focal")) {
            let Some(output) = t.output else { continue };
            let record: FocalStart = get_json(inputs.store, &output, FOCAL_KIND)?;
            records.insert(record.sensor, record);
        }
        // Step 2: a sensor with no usable start is searched; a sensor with a metadata start
        // is searched when it has verified pairs and none of them verified. Its K pairs are
        // among them, so none of the K verified either; a sensor with a verified pair outside
        // its K keeps its start (one decode per sensor in the usual case, in the planner).
        let mut marked = BTreeMap::new();
        let mut verified: BTreeMap<SensorId, bool> = BTreeMap::new();
        for image in block.images() {
            if start_calibration(&block.inventory, image).is_none() {
                marked.insert(image.sensor, WHY_NO_FOCAL.to_string());
            } else {
                verified.entry(image.sensor).or_insert(false);
            }
        }
        let mut tried: BTreeSet<SensorId> = BTreeSet::new();
        let first = owners(inputs, "verify-");
        for &[a, b] in &list.pairs {
            if !candidates.contains_key(&[a, b]) {
                continue;
            }
            let (Some(ia), Some(ib)) = (block.inventory.image(a), block.inventory.image(b)) else { continue };
            let open: Vec<SensorId> =
                [ia.sensor, ib.sensor].into_iter().filter(|s| verified.get(s) == Some(&false)).collect();
            if open.is_empty() || marked.contains_key(&ia.sensor) || marked.contains_key(&ib.sensor) {
                continue;
            }
            let pair = format!("{a}-{b}");
            let Some(Ok(name)) = first.get(pair.as_str()).map(|t| t.item(&pair)) else { continue };
            let pair = Verified::decode(&read_bytes(inputs.store, &name)?, &name, &BUDGET)
                .map_err(|e| StageError::Invalid(format!("{name}: {e}")))?;
            for s in open {
                tried.insert(s);
                if matches!(pair.header.outcome, VerifyOutcome::Verified { .. }) {
                    verified.insert(s, true);
                }
            }
        }
        for (s, ok) in verified {
            if !ok && tried.contains(&s) {
                marked.insert(s, WHY_NOT_VERIFIED.to_string());
            }
        }
        Ok(Self { records, marked })
    }

    /// The usable start of an image in the snapshot: its sensor's start record with a start,
    /// else its metadata start unless the sensor is still to search.
    fn usable(&self, block: &Block, image: &ImageRecord) -> Option<StartCalibration> {
        match self.records.get(&image.sensor) {
            Some(r) => r.start().map(|terms| StartCalibration {
                model: r.model,
                width: image.content.width,
                height: image.content.height,
                terms,
            }),
            None if self.marked.contains_key(&image.sensor) => None,
            None => start_calibration(&block.inventory, image),
        }
    }
}

/// The pair list of the stage so far: that of the rescue task, which holds every pair of the pairs
/// task, once it ended; before, that of the pairs task.
fn pair_list(inputs: &StageInputs<'_>) -> Result<(ContentHash, PairList), StageError> {
    let t = task_named(inputs, RESCUE_NAME)
        .or_else(|| task_named(inputs, "pairs"))
        .ok_or_else(|| StageError::Invalid("no pair list".into()))?;
    let name = t.output.ok_or_else(|| StageError::Invalid("the pairs task has no output".into()))?;
    Ok((name, read_pairs(inputs.store, &name)?))
}

/// The features of each eligible image: its artifact or its absence reason.
fn features_of(inputs: &StageInputs<'_>, block: &Block) -> BTreeMap<ImageId, Result<ContentHash, String>> {
    block.images().into_iter().map(|i| (i.id, item_of(inputs, "features-", &i.id.to_string()))).collect()
}

/// The calibrations of a pair, in text and in value.
fn calibrations(block: &Block, a: ImageId, b: ImageId) -> Result<(String, String), StageError> {
    let of = |id: ImageId| -> Result<String, StageError> {
        let image = block.inventory.image(id).ok_or_else(|| {
            StageError::Invalid(format!("the pair names image {id}, which is not in the inventory"))
        })?;
        calibration_text(&start_calibration(&block.inventory, image))
    };
    Ok((of(a)?, of(b)?))
}

/// The layout of the tracks task, from the ended tasks and the reused results.
fn layout(inputs: &StageInputs<'_>, block: &Block, list: &PairList) -> Result<Layout, StageError> {
    let features = features_of(inputs, block);
    let images = block
        .images()
        .into_iter()
        .map(|i| {
            let f = features.get(&i.id).cloned().unwrap_or_else(|| Err("not_planned".into()));
            TrackImage {
                image: i.id,
                width: i.content.width,
                height: i.content.height,
                features: f.as_ref().ok().copied(),
                absent: f.err(),
                locations: 0,
                keypoints: 0,
                tracks: 0,
                low_coverage: false,
            }
        })
        .collect();
    let group_of = owners(inputs, "matches-");
    let rematched = owners(inputs, &format!("{}-", REMATCH.groups));
    let verifications = Verifications::of(inputs);
    let mut pairs = Vec::with_capacity(list.pairs.len());
    for &[a, b] in &list.pairs {
        let mut record = PairRecord {
            a,
            b,
            state: PairState::Absent,
            reason: None,
            candidates: None,
            verified: None,
            support: None,
            inliers: 0,
            guided: 0,
            weak: false,
            link: None,
            critical: None,
            weak_cut: false,
        };
        let (Some(Ok(_)), Some(Ok(_))) = (features.get(&a), features.get(&b)) else {
            record.reason = Some("features_absent".into());
            pairs.push(record);
            continue;
        };
        let pair = format!("{a}-{b}");
        let matched = match group_of.get(pair.as_str()) {
            Some(t) => t.item(&pair),
            None => Err("not_planned".into()),
        };
        let candidates = match matched {
            Ok(c) => c,
            Err(reason) => {
                record.reason = Some(reason);
                pairs.push(record);
                continue;
            }
        };
        record.candidates = Some(candidates);
        match verifications.latest_of(a, b) {
            Ok((v, again)) => {
                // A re-matched pair's verification is of the re-match's candidates.
                if again {
                    let c = rematched.get(pair.as_str()).map(|t| t.item(&pair));
                    record.candidates = Some(c.and_then(Result::ok).ok_or_else(|| {
                        StageError::Invalid(format!("pair {pair}: a re-match verified with no candidates"))
                    })?);
                }
                record.verified = Some(v);
                // The tracks task sets the state from the verified artifact.
                record.state = PairState::Unresolved;
            }
            Err(reason) => record.reason = Some(reason),
        }
        pairs.push(record);
    }
    let used = block.images();
    let sensors = if block.stationary { used.iter().map(|i| i.sensor).collect() } else { Vec::new() };
    let mut masks = BTreeMap::new();
    for image in used.iter().filter(|i| detection_mask(block, i).is_some() || block.mask_tie_points) {
        if image.mask.is_none() && block.inventory.sensor(image.sensor).is_none_or(|s| s.circle.is_none()) {
            continue;
        }
        let region: UsableRegion = get_json(inputs.store, &image.region, c01_ingest::REGION_KIND)?;
        if let Some(valid) = region.valid {
            masks.insert(image.id, valid);
        }
    }
    let candidates = candidates_of(inputs, list);
    let starts = Starts::read(inputs, block, list, &candidates)?.records.into_values().collect();
    // The setting acts only where a mask or a circle is there: with none, it leaves the key alone.
    let mask_tie_points = block.mask_tie_points && !masks.is_empty();
    Ok(Layout {
        images,
        pairs,
        sensors,
        masks,
        mask_tie_points,
        starts,
        hop_limit: HOP_LIMIT,
        held: Vec::new(),
    })
}

/// Whether the current tracks were made from this layout.
fn same_tracks_inputs(header: &TracksHeader, layout: &Layout) -> bool {
    let images = |i: &TrackImage| (i.image, i.width, i.height, i.features, i.absent.clone());
    let pairs =
        |p: &PairRecord| (p.a, p.b, p.candidates, p.verified, p.verified.is_none().then(|| p.reason.clone()));
    header.images.len() == layout.images.len()
        && header.pairs.len() == layout.pairs.len()
        && header.images.iter().map(images).eq(layout.images.iter().map(images))
        && header.pairs.iter().map(pairs).eq(layout.pairs.iter().map(pairs))
        && header.starts == layout.starts
}

/// Why a link is critical, by its class (none for an ordinary link).
fn critical_of(class: graph::LinkClass) -> Option<Critical> {
    match class {
        graph::LinkClass::Ordinary => None,
        graph::LinkClass::Bridge => Some(Critical::Bridge),
        graph::LinkClass::WeakCut { links } => Some(Critical::WeakCut { links }),
        graph::LinkClass::LongLoop { hops } => Some(Critical::LongLoop { hops }),
    }
}

/// The critical evidence of each link of a graph classified again (`classes`, one per link of
/// `links`): its class there, else its evidence in the first graph when that held it critical
/// (sparse §5.3 "Rescue pass": a link that was critical stays so).
fn with_held(
    classes: Vec<graph::LinkClass>,
    links: impl Iterator<Item = [ImageId; 2]>,
    held: &[HeldLink],
) -> Vec<Option<Critical>> {
    let held: BTreeMap<[ImageId; 2], Critical> = held.iter().map(|h| (h.pair, h.critical)).collect();
    classes
        .into_iter()
        .zip(links)
        .map(|(class, pair)| critical_of(class).or_else(|| held.get(&pair).copied()))
        .collect()
}

/// The header of a verified pair, by a ranged read of its chunk 1 (the inliers stay on disk).
fn read_verified_header(store: &dyn ArtifactStore, name: &ContentHash) -> Result<VerifiedHeader, StageError> {
    let read = || -> Result<VerifiedHeader, TaskFailure> {
        let head = store.head(name, &BUDGET)?;
        let header = store.chunk(name, &head, 1, &BUDGET)?;
        Verified::decode_header_chunk(&head, &header).map_err(|e| content_error(name, e))
    };
    read().map_err(|e| StageError::Unavailable(format!("{name}: {e}")))
}

/// The header of candidates, by a ranged read of its chunk 1.
fn read_candidate_header(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<CandidateHeader, StageError> {
    let read = || -> Result<CandidateHeader, TaskFailure> {
        let head = store.head(name, &BUDGET)?;
        let header = store.chunk(name, &head, 1, &BUDGET)?;
        Candidates::decode_header_chunk(&head, &header).map_err(|e| content_error(name, e))
    };
    read().map_err(|e| StageError::Unavailable(format!("{name}: {e}")))
}

/// The stated values by which the planner classifies the view graph: those of the tracks task.
fn graph_settings() -> graph::CriticalSettings {
    graph::CriticalSettings { hop_limit: HOP_LIMIT, ..Default::default() }
}

/// The view graph of the verified pairs as the tracks task will see it, for the planner: on the
/// image table of the block, by the searched inliers, read from the headers of the verified pairs
/// alone (the inliers stay on disk).
struct ViewGraph {
    images: Vec<ImageId>,
    links: Vec<graph::Link>,
    /// The pair and the verified header of each link.
    linked: Vec<([ImageId; 2], VerifiedHeader)>,
}

impl ViewGraph {
    /// The graph of `pairs` (in list order) with the verification that `verification` gives each.
    fn read(
        inputs: &StageInputs<'_>,
        block: &Block,
        pairs: &[[ImageId; 2]],
        verification: impl Fn(ImageId, ImageId) -> Option<ContentHash>,
    ) -> Result<Self, StageError> {
        use rayon::prelude::*;
        let images: Vec<ImageId> = block.images().iter().map(|i| i.id).collect();
        let index: BTreeMap<ImageId, u32> = (0u32..).zip(&images).map(|(k, i)| (*i, k)).collect();
        let named: Vec<([ImageId; 2], ContentHash)> =
            pairs.iter().filter_map(|&[a, b]| Some(([a, b], verification(a, b)?))).collect();
        let headers: Vec<VerifiedHeader> =
            named.par_iter().map(|(_, v)| read_verified_header(inputs.store, v)).collect::<Result<_, _>>()?;
        let (mut links, mut linked) = (Vec::new(), Vec::new());
        for ((pair, _), header) in named.into_iter().zip(headers) {
            let VerifyOutcome::Verified { inliers, guided, .. } = header.outcome else { continue };
            let (Some(&a), Some(&b)) = (index.get(&pair[0]), index.get(&pair[1])) else { continue };
            links.push(graph::Link { a, b, quality: inliers.saturating_sub(guided) });
            linked.push((pair, header));
        }
        Ok(Self { images, links, linked })
    }
}

/// The critical links of the view graph of `pairs` with the verification that `verification`
/// gives each (sparse §5.4 "Which links are critical"), classified as the tracks task classifies
/// them. Each with its verified header.
fn critical_links(
    inputs: &StageInputs<'_>,
    block: &Block,
    pairs: &[[ImageId; 2]],
    verification: impl Fn(ImageId, ImageId) -> Option<ContentHash>,
) -> Result<BTreeMap<[ImageId; 2], (Critical, VerifiedHeader)>, StageError> {
    let graph = ViewGraph::read(inputs, block, pairs, verification)?;
    let classes = graph::classify(graph.images.len(), &graph.links, &graph_settings());
    Ok(graph
        .linked
        .into_iter()
        .zip(classes)
        .filter_map(|((pair, header), class)| Some((pair, (critical_of(class)?, header))))
        .collect())
}

/// The links held critical from the first view graph ([`Layout::held`]): when the rescue pass
/// added pairs or the exact re-match ran, the critical links of the graph of the pair list
/// without the rescue pairs and with the first verifications.
fn held_links(inputs: &StageInputs<'_>, block: &Block, list: &PairList) -> Result<Vec<HeldLink>, StageError> {
    let added: BTreeSet<[ImageId; 2]> = list
        .selection
        .iter()
        .filter_map(|s| s.rescue.as_ref())
        .flat_map(|r| r.added.iter().copied())
        .collect();
    let again = inputs.tasks.iter().any(|t| t.name.starts_with(&format!("{}-", REMATCH.groups)));
    if added.is_empty() && !again {
        return Ok(Vec::new());
    }
    let first: Vec<[ImageId; 2]> = list.pairs.iter().copied().filter(|p| !added.contains(p)).collect();
    let verifications = Verifications::of(inputs);
    let critical = critical_links(inputs, block, &first, |a, b| verifications.first(a, b).ok())?;
    Ok(critical.into_iter().map(|(pair, (critical, _))| HeldLink { pair, critical }).collect())
}

/// The pairs of the exact re-match of this job (plans/fv/jobs.md §4.4): those it checked, and
/// the critical pairs it planned that ended with no result (skipped), whose first result stays.
fn rematched(inputs: &StageInputs<'_>) -> (Vec<[ImageId; 2]>, Vec<[ImageId; 2]>) {
    let verifications = Verifications::of(inputs);
    let planned: BTreeSet<[ImageId; 2]> = owners(inputs, &format!("{}-", REMATCH.groups))
        .keys()
        .filter_map(|item| {
            let (a, b) = item.split_once('-')?;
            Some([a.parse().ok()?, b.parse().ok()?])
        })
        .collect();
    planned.into_iter().partition(|&[a, b]| verifications.latest_of(a, b).is_ok_and(|(_, again)| again))
}

/// The C2 package.
#[derive(Debug)]
pub struct MatchPackage;

pub static STAGE: MatchPackage = MatchPackage;

impl MatchPackage {
    /// Round 1: the pair list and the features of each image, in batches of up to
    /// [`FEATURE_BATCH`] images with item keys (plans/fv/jobs.md §4.3 "Item keys inside
    /// batches"). An image whose features another committed batch holds is a batch of its own,
    /// whose lookup binds that result (an item hit), so a changed block computes only its new
    /// images. With nothing to run it goes on to the next round at once.
    fn plan_features(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let product = *inputs
            .reads
            .get("c01")
            .ok_or_else(|| StageError::Invalid("the inventory (c01) is not bound".into()))?;
        let mut tasks = Vec::new();
        let images = block.images();
        if !block.pairing.needs_features() {
            let count = images.len() as u64;
            let memory = pairs_memory(count, 0, block.pairing.most_pairs(count));
            Room::of(&inputs.budget, 1).holds(memory, &format!("the pair selection of {count} images"))?;
            let mut params = block.pairs_params();
            params.insert(runs::PARAM_MEMORY.to_string(), memory.to_string());
            tasks.push(PlannedTask {
                name: "pairs".into(),
                kind: &PAIRS,
                items: vec![],
                item_specs: vec![],
                inputs: vec![product],
                after: vec![],
                after_items: vec![],
                params,
            });
        }
        let (reused, computed): (Vec<&ImageRecord>, Vec<&ImageRecord>) = images
            .iter()
            .partition(|i| inputs.items.reusable(&FEATURES, &features_item(block, i, 0), &[i.region]));
        for batch in reused.chunks(1).chain(computed.chunks(FEATURE_BATCH)) {
            let Some(first) = batch.first() else { continue };
            tasks.push(PlannedTask {
                name: format!("features-{}", first.id),
                kind: &FEATURES,
                items: batch.iter().map(|i| i.id.to_string()).collect(),
                item_specs: (0u32..).zip(batch).map(|(n, i)| features_item(block, i, n)).collect(),
                inputs: batch.iter().map(|i| i.region).collect(),
                after: vec![],
                after_items: vec![],
                params: {
                    let (cpu, every) = features_memory(block, batch, inputs.budget.cpu);
                    BTreeMap::from([
                        (CPU_MEMORY_PARAM.to_string(), cpu.to_string()),
                        (runs::PARAM_MEMORY.to_string(), every.to_string()),
                        (GPU_MEMORY_PARAM.to_string(), features_gpu_memory(block, batch).to_string()),
                    ])
                },
            });
        }
        if tasks.is_empty() {
            return self.plan_after_features(inputs, block);
        }
        Ok(Planned { tasks, complete: false })
    }

    /// After the features: the selection by similarity, else the matching.
    fn plan_after_features(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        if block.pairing.needs_features() {
            self.plan_global(inputs, block)
        } else {
            self.plan_pairs(inputs, block)
        }
    }

    /// Round 1b, by similarity only: the global descriptor of each feature set, and the pairs
    /// task after them. Both are planned every time: the task cache gives an unchanged result
    /// again. The sets are items of batches of up to [`GLOBAL_SETS`] (plans/fv/jobs.md §4.3 "Item
    /// keys inside batches"); a set whose descriptor another committed batch holds is a batch of
    /// its own, whose lookup binds it. The pairs task reads each descriptor by item, in the
    /// order of the sets' first images, so its inputs do not depend on the batches.
    fn plan_global(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let product = *inputs
            .reads
            .get("c01")
            .ok_or_else(|| StageError::Invalid("the inventory (c01) is not bound".into()))?;
        let method = global::Codebook::builtin().map_err(StageError::Invalid)?.method();
        let mut features_text = Vec::new();
        let features = features_of(inputs, block);
        let keypoints = keypoints_of(inputs, features.values().filter_map(|f| f.as_ref().ok().copied()))?;
        // Images of one source content share their feature set and its descriptor: the set is
        // the item, named by its first image.
        let mut sets: Vec<(ImageId, ContentHash)> = Vec::new();
        for (id, f) in features {
            let Ok(f) = f else { continue };
            features_text.push(format!("{id}:{f}"));
            if !sets.iter().any(|(_, g)| *g == f) {
                sets.push((id, f));
            }
        }
        let item = |at: u32| ItemSpec {
            inputs: vec![at],
            params: BTreeMap::from([(GLOBAL_METHOD_PARAM.to_string(), method.clone())]),
            access: BTreeMap::new(),
        };
        let (reused, computed): (Vec<(ImageId, ContentHash)>, Vec<_>) =
            sets.iter().partition(|(_, f)| inputs.items.reusable(&GLOBAL, &item(0), &[*f]));
        let mut tasks: Vec<PlannedTask> = Vec::new();
        let mut batch_of: BTreeMap<ContentHash, String> = BTreeMap::new();
        for batch in reused.chunks(1).chain(computed.chunks(GLOBAL_SETS)) {
            let name = format!("global-{}", batch[0].0);
            let counts: Vec<u64> =
                batch.iter().map(|(_, f)| keypoints.get(f).copied().unwrap_or(0)).collect();
            for (_, f) in batch {
                batch_of.insert(*f, name.clone());
            }
            tasks.push(PlannedTask {
                name,
                kind: &GLOBAL,
                items: batch.iter().map(|(id, _)| id.to_string()).collect(),
                item_specs: (0..batch.len() as u32).map(item).collect(),
                inputs: batch.iter().map(|(_, f)| *f).collect(),
                after: vec![],
                after_items: vec![],
                params: BTreeMap::from([(
                    runs::PARAM_MEMORY.to_string(),
                    global_memory(&counts).to_string(),
                )]),
            });
        }
        let after_items = sets.iter().filter_map(|(id, f)| Some((batch_of.get(f)?.clone(), id.to_string())));
        let after_items = after_items.collect();
        let mut params = block.pairs_params();
        let components =
            (global::Codebook::builtin().map_err(StageError::Invalid)?.k() * DESCRIPTOR_LEN) as u64;
        let images = features_text.len() as u64;
        let memory = pairs_memory(images, components, block.pairing.most_pairs(images));
        Room::of(&inputs.budget, 1).holds(memory, &format!("the pair selection of {images} images"))?;
        params.insert(runs::PARAM_MEMORY.to_string(), memory.to_string());
        params.insert(FEATURES_PARAM.to_string(), features_text.join(" "));
        tasks.push(PlannedTask {
            name: "pairs".into(),
            kind: &PAIRS,
            items: vec![],
            item_specs: vec![],
            inputs: vec![product],
            after: vec![],
            after_items,
            params,
        });
        Ok(Planned { tasks, complete: false })
    }

    /// Round 2: matching and verification of each pair with both feature sets. The pairs are
    /// items of match groups (plans/fv/jobs.md §4.3 "Item keys inside batches"): a pair whose
    /// candidates another committed group holds is a group of its own, whose lookup binds them
    /// (an item hit). Each verification reads its pair's candidates by item, so its key is
    /// that of the candidates and the two starts, in any grouping: the task cache gives a
    /// verified pair again only for the same candidates and the same two starts. With nothing
    /// to run it goes on to the last round at once.
    ///
    /// With such pairs (a continued job, or a changed start) the round has two steps (pxc-44s2):
    /// first their groups alone, which bind with no runner; then the verifications of their
    /// candidates, alone only where another batch verified the pair with these inputs, the others
    /// in runs of up to [`VERIFY_PAIRS`] beside the groups of the pairs still to match and their
    /// verifications. A verification of one pair to a task left a continued job on
    /// fullframe-2047 with 93,044 tasks of ~20 ms, granted at ~14 a second, and the cores idle.
    fn plan_pairs(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let (_, list) = pair_list(inputs)?;
        if list.pairs.is_empty() {
            // Nothing to match: assembly ends with no valid solution and the reason.
            return Ok(Planned { tasks: vec![], complete: true });
        }
        let features = features_of(inputs, block);
        // The pairs to match, in list order (by a, then b), with their verification parameters.
        let mut to_match: Vec<ToMatch> = Vec::new();
        for &[a, b] in &list.pairs {
            let (Some(Ok(fa)), Some(Ok(fb))) = (features.get(&a), features.get(&b)) else { continue };
            let (ca, cb) = calibrations(block, a, b)?;
            let starts = [a, b].iter().all(|i| {
                block.inventory.image(*i).is_some_and(|r| start_calibration(&block.inventory, r).is_some())
            });
            let search = subset::with_rule(block.search_policy.search_of(starts), block.method.rule);
            to_match.push((a, b, *fa, *fb, block.verify_params(ca, cb), search));
        }
        let held = owners(inputs, "matches-");
        let tasks = if held.is_empty() {
            let (reused, computed) = reused_or_computed(inputs, to_match);
            if reused.is_empty() {
                self.match_tasks(inputs, block, (vec![], computed), true, FIRST)?
            } else {
                // The first step: the groups of the reused pairs alone.
                self.match_tasks(inputs, block, (reused, vec![]), false, FIRST)?
            }
        } else {
            // The second step: the pairs that a group of the first step holds are verified from
            // their candidates; the others are matched and verified as in a job with no reuse.
            let (bound, computed): (Vec<ToMatch>, Vec<ToMatch>) =
                to_match.into_iter().partition(|p| held.contains_key(format!("{}-{}", p.0, p.1).as_str()));
            let mut tasks = self.match_tasks(inputs, block, (vec![], computed), true, FIRST)?;
            // The groups first (the grant order): the verifications of the bound pairs are ready
            // now, those of the new groups when their group ends.
            let at = tasks.iter().position(|t| t.name.starts_with("verify-")).unwrap_or(tasks.len());
            let verifications = bound_verifications(inputs, &held, bound)?;
            tasks.splice(at..at, verifications);
            tasks
        };
        if tasks.is_empty() {
            return self.plan_tracks(inputs, block);
        }
        Ok(Planned { tasks, complete: false })
    }

    /// The match groups of `reused` (each pair alone, so that its lookup binds its candidates)
    /// and of `computed` (in runs, [`match_groups`]), given in list order, named by their
    /// `generation`; with `verify`, the verifications of their pairs too.
    fn match_tasks(
        &self,
        inputs: &StageInputs<'_>,
        block: &Block,
        (reused, computed): (Vec<ToMatch>, Vec<ToMatch>),
        verify: bool,
        generation: Generation,
    ) -> Result<Vec<PlannedTask>, StageError> {
        let policy = if generation.exact { subset::Policy::ExactFull } else { block.search_policy };
        let keypoints = keypoints_of(inputs, reused.iter().chain(&computed).flat_map(|p| [p.2, p.3]))?;
        let mut tasks = Vec::new();
        let limits: BTreeMap<ImageId, u64> =
            block.images().iter().map(|i| (i.id, block.limit_of(i))).collect();
        let ids: Vec<[ImageId; 2]> = computed.iter().map(|p| [p.0, p.1]).collect();
        let groups = (0..reused.len()).map(|k| (&reused, k..k + 1)).chain(
            match_groups(&ids, |i| limits.get(&i).copied().unwrap_or(0).saturating_mul(FEATURE_BYTES))
                .into_iter()
                .map(|r| (&computed, r)),
        );
        // The groups go before the verifications in the plan, which is the grant order: when a
        // group ends, the next group gets its GPU slot (and its CPU slot) before the verifications
        // of the ended group take the CPU slots.
        let mut verifications = Vec::new();
        for (pairs, range) in groups {
            let group = &pairs[range];
            let Some(first) = group.first() else { continue };
            let name = pair_name(generation.groups, first.0, first.1);
            // Each image's feature set once, in the order the pairs first use it; each pair is
            // an item whose inputs are its two feature sets.
            let mut inputs_of: Vec<ContentHash> = Vec::new();
            let mut item_specs: Vec<ItemSpec> = Vec::with_capacity(group.len());
            for (_, _, fa, fb, _, search) in group {
                let (fa, fb) = (*fa, *fb);
                let mut position = |f: ContentHash| match inputs_of.iter().position(|g| *g == f) {
                    Some(at) => at as u32,
                    None => {
                        inputs_of.push(f);
                        (inputs_of.len() - 1) as u32
                    }
                };
                let pa = position(fa);
                item_specs.push(pair_item(vec![pa, position(fb)], search));
            }
            let sets: Vec<u64> = inputs_of.iter().map(|f| keypoints.get(f).copied().unwrap_or(0)).collect();
            let places: Vec<(u32, u32)> = item_specs
                .iter()
                .filter_map(|s| match s.inputs[..] {
                    [a, b] => Some((a, b)),
                    _ => None,
                })
                .collect();
            let kinds: Vec<_> = group.iter().map(|p| subset::kind_of(&p.5)).collect();
            let memory = match_group_memory(&sets, &places, kinds.contains(&Ok(subset::Kind::Shortlist)));
            let mut params = BTreeMap::from([
                (SEARCH_POLICY_PARAM.to_string(), policy.text()),
                (runs::PARAM_MEMORY.to_string(), memory.to_string()),
            ]);
            // The GPU memory of a group of full searches from its sets (a subset search reads
            // smaller sets made in the task: the kernel's typical size); a group with shortlist
            // searches holds none.
            if kinds.contains(&Ok(subset::Kind::Shortlist)) {
                params.insert(GPU_MEMORY_PARAM.to_string(), "0".to_string());
            } else if kinds.iter().all(|k| *k == Ok(subset::Kind::ExactFull)) {
                let counts: Vec<usize> = sets.iter().map(|&n| n as usize).collect();
                let pairs: Vec<(usize, usize)> =
                    places.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
                let gpu = search_gpu::group_device_bytes(&counts, &pairs);
                params.insert(GPU_MEMORY_PARAM.to_string(), gpu.to_string());
            }
            tasks.push(PlannedTask {
                name: name.clone(),
                kind: &MATCH_GROUP,
                items: group.iter().map(|p| format!("{}-{}", p.0, p.1)).collect(),
                item_specs,
                inputs: inputs_of,
                after: vec![],
                after_items: vec![],
                params,
            });
            if !verify {
                continue;
            }
            // The pairs of one match group: they become ready together. A pair whose candidates
            // another batch holds is alone here too, so the lookup binds its old verification.
            for some in group.chunks(VERIFY_PAIRS) {
                let pairs = some.iter().map(|(a, b, fa, fb, params, _)| ToVerify {
                    pair: [*a, *b],
                    features: [*fa, *fb],
                    candidates: CandidatesOf::Group(&name),
                    params: params.clone(),
                });
                verifications.extend(verify_task(generation.verify, pairs.collect(), &keypoints));
            }
        }
        tasks.extend(verifications);
        Ok(tasks)
    }

    /// After the verifications and the calibration-start sequence: the rescue pass (sparse §5.3
    /// "Rescue pass") when the verified pairs leave the images in separate parts or in parts that
    /// weak links alone join ([`graph::firm_parts`]), else the tracks. It belongs to the modes by
    /// similarity; a list, an order or a position that the user chose stays as it is. An image with
    /// no features is in no part.
    fn plan_rescue(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        if block.rescue == 0 || !block.pairing.needs_features() {
            return self.plan_rematch(inputs, block);
        }
        let (list_name, list) = pair_list(inputs)?;
        let globals: Vec<ContentHash> =
            list.selection.iter().flat_map(|s| &s.descriptors).map(|d| d.global).collect();
        let features: BTreeMap<ImageId, ContentHash> =
            features_of(inputs, block).into_iter().filter_map(|(i, f)| Some((i, f.ok()?))).collect();
        // With every pair tried there is nothing to propose.
        if list.pairs.len() as u64 >= pairs::pair_count(list.images.len() as u64) {
            return self.plan_rematch(inputs, block);
        }
        let verifications = Verifications::of(inputs);
        let graph = ViewGraph::read(inputs, block, &list.pairs, |a, b| verifications.latest(a, b).ok())?;
        let lists: Vec<Vec<ImageId>> = graph::firm_parts(graph.images.len(), &graph.links, &graph_settings())
            .into_iter()
            .map(|part| {
                let images = part.into_iter().map(|i| graph.images[i as usize]);
                images.filter(|i| features.contains_key(i)).collect::<Vec<_>>()
            })
            .filter(|part| !part.is_empty())
            .collect();
        if lists.len() < 2 {
            return self.plan_rematch(inputs, block);
        }
        let text = |ids: &Vec<ImageId>| ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        let parts: Vec<String> = lists.iter().map(text).collect();
        let named: Vec<String> = features.iter().map(|(i, f)| format!("{i}:{f}")).collect();
        let components =
            (global::Codebook::builtin().map_err(StageError::Invalid)?.k() * DESCRIPTOR_LEN) as u64;
        let images = named.len() as u64;
        let most = (images * u64::from(block.rescue)).min(pairs::pair_count(images));
        let memory = rescue_propose_memory(images, components, list.pairs.len() as u64 + most);
        Room::of(&inputs.budget, 1).holds(memory, &format!("the rescue of {} parts", parts.len()))?;
        let mut globals = globals;
        globals.sort_unstable();
        globals.dedup();
        let mut params = BTreeMap::from([
            (PARTS_PARAM.to_string(), parts.join(" ")),
            (FEATURES_PARAM.to_string(), named.join(" ")),
            (PAIR_RESCUE.to_string(), block.rescue.to_string()),
            (runs::PARAM_MEMORY.to_string(), memory.to_string()),
        ]);
        // The index and its parameters are an input of the key where a part has one, as in the
        // pairs task's.
        if let Some(index) = rescue::searches(&lists).iter().find(|s| **s != pairs::Search::Exact) {
            params.insert(SIMILARITY_INDEX.to_string(), index.key());
        }
        let task = PlannedTask {
            name: RESCUE_PROPOSE_NAME.into(),
            kind: &RESCUE_PROPOSE,
            items: vec![],
            item_specs: vec![],
            inputs: std::iter::once(list_name).chain(globals).collect(),
            after: vec![],
            after_items: vec![],
            params,
        };
        Ok(Planned { tasks: vec![task], complete: false })
    }

    /// The proposals of the rescue pass: their artifact and its content.
    fn rescue_proposed(inputs: &StageInputs<'_>) -> Result<(ContentHash, Proposed), StageError> {
        let name = task_named(inputs, RESCUE_PROPOSE_NAME)
            .and_then(|t| t.output)
            .ok_or_else(|| StageError::Invalid("the rescue pass has no proposals".into()))?;
        Ok((name, get_json(inputs.store, &name, PROPOSED_KIND)?))
    }

    /// After the proposals: the cheap checks, each of as many pairs as a node's memory holds the
    /// images of ([`RescueRoom`]), up to [`rescue::CHECK_PAIRS`]. With nothing to check it goes
    /// on to the choice.
    fn plan_rescue_checks(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let (_, proposed) = Self::rescue_proposed(inputs)?;
        if proposed.pairs.is_empty() {
            return self.plan_rescue_choice(inputs, block);
        }
        let named: BTreeSet<ImageId> = proposed.pairs.iter().flatten().copied().collect();
        let features: BTreeMap<ImageId, ContentHash> = features_of(inputs, block)
            .into_iter()
            .filter_map(|(i, f)| Some((i, f.ok().filter(|_| named.contains(&i))?)))
            .collect();
        let largest = keypoints_of(inputs, features.values().copied())?.into_values().max().unwrap_or(0);
        let node = Room::of(&inputs.budget, 1);
        let room = RescueRoom::new(largest, inputs.budget.cpu.max(1));
        node.holds(room.memory(2, rescue::CHECK_PAIRS), "the cheap check of a rescue pair")?;
        let runs = rescue::check_runs(&proposed.pairs, room.images(node), rescue::CHECK_PAIRS);
        let mut tasks = Vec::with_capacity(runs.len());
        for (k, run) in runs.iter().enumerate() {
            let images: BTreeSet<ImageId> = run.iter().flatten().copied().collect();
            let sets: Vec<(ImageId, ContentHash)> =
                images.iter().filter_map(|i| Some((*i, *features.get(i)?))).collect();
            let texts: Vec<String> = sets.iter().map(|(i, f)| format!("{i}:{f}")).collect();
            let pairs: Vec<String> = run.iter().map(|[a, b]| format!("{a}-{b}")).collect();
            tasks.push(PlannedTask {
                name: format!("{RESCUE_CHECK_PREFIX}{k}"),
                kind: &RESCUE_CHECK,
                items: vec![],
                item_specs: vec![],
                inputs: sets.iter().map(|(_, f)| *f).collect::<BTreeSet<_>>().into_iter().collect(),
                after: vec![],
                after_items: vec![],
                params: BTreeMap::from([
                    ("pairs".to_string(), pairs.join(" ")),
                    (FEATURES_PARAM.to_string(), texts.join(" ")),
                    (runs::PARAM_MEMORY.to_string(), room.memory(images.len(), run.len()).to_string()),
                ]),
            });
        }
        Ok(Planned { tasks, complete: false })
    }

    /// After the cheap checks: the choice of the pairs to match in full, which needs the best of
    /// each image over all checks.
    fn plan_rescue_choice(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let (list_name, list) = pair_list(inputs)?;
        let (proposed_name, proposed) = Self::rescue_proposed(inputs)?;
        let checks = inputs.tasks.iter().filter(|t| t.name.starts_with(RESCUE_CHECK_PREFIX));
        let checks: Vec<ContentHash> = checks
            .map(|t| t.output.ok_or_else(|| StageError::Invalid(format!("{} has no output", t.name))))
            .collect::<Result<_, _>>()?;
        let pairs = list.pairs.len() as u64 + proposed.pairs.len() as u64;
        let memory = MATCH_TASK_BASE + pairs * RESCUE_PAIR_BYTES;
        Room::of(&inputs.budget, 1).holds(memory, "the choice of the rescue pairs")?;
        let task = PlannedTask {
            name: RESCUE_NAME.into(),
            kind: &RESCUE,
            items: vec![],
            item_specs: vec![],
            inputs: [list_name, proposed_name].into_iter().chain(checks).collect(),
            after: vec![],
            after_items: vec![],
            params: BTreeMap::from([
                (PAIR_RESCUE.to_string(), block.rescue.to_string()),
                (runs::PARAM_MEMORY.to_string(), memory.to_string()),
            ]),
        };
        Ok(Planned { tasks: vec![task], complete: false })
    }

    /// After the rescue task: its pairs, matched and verified as any other, with the starts that
    /// the calibration-start sequence settled; then the tracks. One round (sparse §5.3).
    fn plan_rescued(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let (_, list) = pair_list(inputs)?;
        let added = list.selection.iter().filter_map(|s| s.rescue.as_ref()).flat_map(|r| &r.added);
        let matched = owners(inputs, "matches-");
        let candidates = candidates_of(inputs, &list);
        let starts = Starts::read(inputs, block, &list, &candidates)?;
        let features = features_of(inputs, block);
        let mut to_match: Vec<ToMatch> = Vec::new();
        for &[a, b] in added {
            if matched.contains_key(format!("{a}-{b}").as_str()) {
                return self.plan_rematch(inputs, block);
            }
            let (Some(Ok(fa)), Some(Ok(fb))) = (features.get(&a), features.get(&b)) else { continue };
            let (Some(ia), Some(ib)) = (block.inventory.image(a), block.inventory.image(b)) else { continue };
            let [sa, sb] =
                [ia, ib].map(|i| starts.usable(block, i).or_else(|| start_calibration(&block.inventory, i)));
            let search = block.search_policy.search_of(sa.is_some() && sb.is_some());
            let params = block.verify_params(calibration_text(&sa)?, calibration_text(&sb)?);
            to_match.push((a, b, *fa, *fb, params, subset::with_rule(search, block.method.rule)));
        }
        let tasks = self.match_tasks(inputs, block, reused_or_computed(inputs, to_match), true, FIRST)?;
        if tasks.is_empty() {
            return self.plan_rematch(inputs, block);
        }
        Ok(Planned { tasks, complete: false })
    }

    /// A round of the focal-start search (sparse §5.4 "Calibration-start sequence", step 3): a
    /// task per sensor to search that has no start record yet and has an eligible pair in the
    /// committed snapshot of the starts. With nothing to search it goes on to the rescue pass.
    fn plan_focal(&self, inputs: &StageInputs<'_>, block: &Block, round: u32) -> Result<Planned, StageError> {
        if round > FOCAL_ROUNDS {
            return self.plan_rescue(inputs, block);
        }
        let (_, list) = pair_list(inputs)?;
        let features = features_of(inputs, block);
        let candidates = candidates_of(inputs, &list);
        let starts = Starts::read(inputs, block, &list, &candidates)?;
        let mut tasks = Vec::new();
        for (sensor, why) in &starts.marked {
            if starts.records.contains_key(sensor) {
                continue;
            }
            let Some(record) = block.inventory.sensor(*sensor) else { continue };
            let mut task_inputs: Vec<ContentHash> = Vec::new();
            let mut index = |h: ContentHash| match task_inputs.iter().position(|g| *g == h) {
                Some(k) => k as u32,
                None => {
                    task_inputs.push(h);
                    (task_inputs.len() - 1) as u32
                }
            };
            let mut pairs = Vec::new();
            let mut size = None;
            for &[a, b] in &list.pairs {
                let (Some(ia), Some(ib)) = (block.inventory.image(a), block.inventory.image(b)) else {
                    continue;
                };
                if ia.sensor != *sensor && ib.sensor != *sensor {
                    continue;
                }
                let (Some(&cn), Some(Ok(fa)), Some(Ok(fb))) =
                    (candidates.get(&[a, b]), features.get(&a), features.get(&b))
                else {
                    continue;
                };
                // The other side's start from the snapshot; a sensor still to search has none.
                let known = |i: &ImageRecord| -> Result<Option<StartCalibration>, ()> {
                    if i.sensor == *sensor { Ok(None) } else { starts.usable(block, i).map(Some).ok_or(()) }
                };
                let (Ok(ka), Ok(kb)) = (known(ia), known(ib)) else { continue };
                let on = if ia.sensor == *sensor { ia } else { ib };
                size.get_or_insert((on.content.width, on.content.height));
                pairs.push(FocalPairPlan {
                    a,
                    b,
                    candidates: index(cn),
                    features: [index(*fa), index(*fb)],
                    known: [ka, kb],
                });
            }
            let Some((width, height)) = size else { continue };
            let plan = FocalPlan {
                sensor: *sensor,
                round,
                width,
                height,
                circle: record.circle.as_ref().map(|c| [c.centre[0], c.centre[1], c.radius]),
                models: models_to_search(record),
                why: why.clone(),
                pairs,
            };
            let text = to_canonical_json(&plan).map_err(|e| StageError::Invalid(e.to_string()))?;
            let text = String::from_utf8(text).map_err(|e| StageError::Invalid(e.to_string()))?;
            // Its memory (pxc-3jn9): the K pairs it scores, chosen here from the candidate counts
            // as the task chooses them, beside its plan.
            let names: Vec<ContentHash> =
                plan.pairs.iter().map(|p| task_inputs[p.candidates as usize]).collect();
            let counts = runs::record_counts(inputs.store, &names).map_err(StageError::from)?;
            let keyed: Vec<((ImageId, ImageId), usize)> =
                plan.pairs.iter().zip(&counts).map(|(p, &n)| ((p.a, p.b), n as usize)).collect();
            let chosen = focal::choose_pairs(&keyed, focal::PAIRS);
            let sets = chosen.iter().flat_map(|&k| plan.pairs[k].features.map(|f| task_inputs[f as usize]));
            let keypoints = keypoints_of(inputs, sets)?;
            let memory = focal_memory(
                text.len(),
                plan.pairs.len(),
                chosen.iter().map(|&k| counts[k]),
                keypoints.values(),
            );
            Room::of(&inputs.budget, 1)
                .holds(memory, &format!("the focal-start search of sensor {sensor}"))?;
            tasks.push(PlannedTask {
                name: format!("focal{round}-{sensor}"),
                kind: &FOCAL,
                items: vec![],
                item_specs: vec![],
                inputs: task_inputs,
                after: vec![],
                after_items: vec![],
                params: BTreeMap::from([
                    (FOCAL_PARAM.to_string(), text),
                    (runs::PARAM_MEMORY.to_string(), memory.to_string()),
                ]),
            });
        }
        if tasks.is_empty() {
            return self.plan_rescue(inputs, block);
        }
        Ok(Planned { tasks, complete: false })
    }

    /// Step 4 of the sequence: the pairs that touch a sensor with a new start of round `round`,
    /// verified again with the starts of the snapshot (guided matching again with them; never
    /// the descriptor search). With nothing to verify it goes on to the next round.
    fn plan_reverify(
        &self,
        inputs: &StageInputs<'_>,
        block: &Block,
        round: u32,
    ) -> Result<Planned, StageError> {
        let (_, list) = pair_list(inputs)?;
        let features = features_of(inputs, block);
        let candidates = candidates_of(inputs, &list);
        let starts = Starts::read(inputs, block, &list, &candidates)?;
        let new: BTreeSet<SensorId> = starts
            .records
            .values()
            .filter(|r| r.round == round && r.start().is_some())
            .map(|r| r.sensor)
            .collect();
        let mut to_verify = Vec::new();
        for &[a, b] in &list.pairs {
            let (Some(ia), Some(ib)) = (block.inventory.image(a), block.inventory.image(b)) else { continue };
            if !new.contains(&ia.sensor) && !new.contains(&ib.sensor) {
                continue;
            }
            let (Some(&cn), Some(Ok(fa)), Some(Ok(fb))) =
                (candidates.get(&[a, b]), features.get(&a), features.get(&b))
            else {
                continue;
            };
            let (Some(sa), Some(sb)) = (starts.usable(block, ia), starts.usable(block, ib)) else { continue };
            let (ca, cb) = (calibration_text(&Some(sa))?, calibration_text(&Some(sb))?);
            to_verify.push(ToVerify {
                pair: [a, b],
                features: [*fa, *fb],
                candidates: CandidatesOf::Committed(cn),
                params: block.verify_params(ca, cb),
            });
        }
        // A pair that another batch verified with these inputs is alone: the lookup binds it.
        let (reused, computed): (Vec<_>, Vec<_>) = to_verify.into_iter().partition(|p| {
            let CandidatesOf::Committed(cn) = p.candidates else { return false };
            let item = ItemSpec { params: p.params.clone(), ..ItemSpec::default() };
            inputs.items.reusable(&VERIFY, &item, &[p.features[0], p.features[1], cn])
        });
        let prefix = format!("reverify{round}");
        let keypoints = keypoints_of(inputs, reused.iter().chain(&computed).flat_map(|p| p.features))?;
        let mut tasks: Vec<PlannedTask> =
            reused.into_iter().filter_map(|p| verify_task(&prefix, vec![p], &keypoints)).collect();
        let mut computed = computed.into_iter().peekable();
        while computed.peek().is_some() {
            let some = computed.by_ref().take(VERIFY_PAIRS).collect();
            tasks.extend(verify_task(&prefix, some, &keypoints));
        }
        if tasks.is_empty() {
            return self.plan_focal(inputs, block, round + 1);
        }
        Ok(Planned { tasks, complete: false })
    }

    /// After the rescue pass: the exact re-match of the critical pairs (plans/fv/jobs.md §4.4 row
    /// "Rescue and exact re-match"; sparse §5.4 "Where each trigger of the exact fallback
    /// acts"). The view graph is classified as the tracks task will, and each critical link whose
    /// first result did not come from the full exact search is matched again with it and
    /// verified with the starts of its first verification; then the tracks. Only a search policy
    /// other than the full exact search gives such results, so with it nothing is read here.
    fn plan_rematch(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        if block.search_policy == subset::Policy::ExactFull {
            return self.plan_tracks(inputs, block);
        }
        let (_, list) = pair_list(inputs)?;
        let verifications = Verifications::of(inputs);
        let mut critical: BTreeMap<[ImageId; 2], VerifiedHeader> =
            critical_links(inputs, block, &list.pairs, |a, b| verifications.latest(a, b).ok())?
                .into_iter()
                .map(|(pair, (_, header))| (pair, header))
                .collect();
        // The links held critical from the graph before the rescue pairs are critical too.
        for HeldLink { pair: [a, b], .. } in held_links(inputs, block, &list)? {
            if let (false, Ok(v)) = (critical.contains_key(&[a, b]), verifications.latest(a, b)) {
                critical.insert([a, b], read_verified_header(inputs.store, &v)?);
            }
        }
        let mut to_match: Vec<ToMatch> = Vec::new();
        for ([a, b], header) in critical {
            if header.fallback.is_some() {
                continue;
            }
            let search = read_candidate_header(inputs.store, &header.candidates)?.search;
            if subset::kind_of(&search).map_err(StageError::Invalid)? == subset::Kind::ExactFull {
                continue;
            }
            let rule = subset::rule_of(&search).map_err(StageError::Invalid)?;
            let params = block.verify_params(
                calibration_text(&header.calibration_a)?,
                calibration_text(&header.calibration_b)?,
            );
            let exact = subset::with_rule(search::SEARCH, rule);
            to_match.push((a, b, header.features_a, header.features_b, params, exact));
        }
        let tasks = self.match_tasks(inputs, block, reused_or_computed(inputs, to_match), true, REMATCH)?;
        if tasks.is_empty() {
            return self.plan_tracks(inputs, block);
        }
        Ok(Planned { tasks, complete: false })
    }

    /// The last round: the sort shards, the tracks and the selection (the task cache gives an
    /// unchanged result again). The shards and the join are sized from the heads of the feature
    /// sets and verified pairs (key points and inliers); a join past the node's memory is refused
    /// with the memory it needs (plans/fv/sparse.md §5.4 "Out-of-core tracks").
    fn plan_tracks(&self, inputs: &StageInputs<'_>, block: &Block) -> Result<Planned, StageError> {
        let (_, list) = pair_list(inputs)?;
        let mut layout = layout(inputs, block, &list)?;
        layout.held = held_links(inputs, block, &list)?;
        let unavailable = |e: TaskFailure| StageError::Unavailable(e.to_string());
        let pairs = std::mem::take(&mut layout.pairs);
        let index: BTreeMap<ImageId, u32> =
            layout.images.iter().enumerate().map(|(i, im)| (im.image, i as u32)).collect();
        let inliers = runs::inlier_counts(inputs.store, &pairs).map_err(unavailable)?;
        let sets: Vec<ContentHash> = layout.images.iter().filter_map(|i| i.features).collect();
        let keypoints = runs::record_counts(inputs.store, &sets).map_err(unavailable)?;
        let mut tasks = Vec::new();
        let ranges = runs::shard_ranges(&inliers);
        for (k, range) in ranges.iter().enumerate() {
            let slice = &pairs[range.clone()];
            let shard = runs::SortShard {
                first: range.start as u32,
                pairs: slice.to_vec(),
                ends: slice.iter().map(|p| Some([*index.get(&p.a)?, *index.get(&p.b)?])).collect(),
            };
            let mut declared: Vec<ContentHash> = slice.iter().filter_map(|p| p.verified).collect();
            declared.sort();
            declared.dedup();
            let matches: u64 = inliers[range.clone()].iter().sum();
            tasks.push(PlannedTask {
                name: format!("sort-{}", k + 1),
                kind: &runs::SORT,
                items: vec![],
                item_specs: vec![],
                inputs: declared,
                after: vec![],
                after_items: vec![],
                params: BTreeMap::from([
                    (runs::SHARD_PARAM.to_string(), canonical(&shard)?),
                    (
                        runs::PARAM_MEMORY.to_string(),
                        runs::sort_memory(slice.len() as u64, matches).to_string(),
                    ),
                ]),
            });
        }
        let masked: Vec<&TrackImage> =
            layout.masks.keys().filter_map(|id| index.get(id).map(|&i| &layout.images[i as usize])).collect();
        let count_of: BTreeMap<ContentHash, u64> =
            sets.iter().copied().zip(keypoints.iter().copied()).collect();
        let size = runs::TrackSize {
            images: layout.images.len() as u64,
            pairs: pairs.len() as u64,
            runs: ranges.len() as u64,
            nodes: keypoints.iter().sum(),
            matches: inliers.iter().sum(),
            masks: masked.iter().map(|i| (u64::from(i.width) * u64::from(i.height)).div_ceil(8)).sum(),
            masked: if layout.mask_tie_points {
                masked.iter().filter_map(|i| count_of.get(&i.features?)).sum()
            } else {
                0
            },
            largest: keypoints.iter().copied().max().unwrap_or(0),
        };
        let (join, select) = (runs::join_memory(&size), runs::select_memory(&size));
        // The join is one unit in the global quality order (sparse §5.4): it cannot be cut, so a
        // node too small for it is a shortfall with the memory it needs.
        Room::of(&inputs.budget, 1).holds(
            join.max(select),
            &format!("the tracks of {} pairs and {} key points", size.pairs, size.nodes),
        )?;
        let mut declared: Vec<ContentHash> =
            layout.images.iter().filter_map(|i| i.features).chain(layout.masks.values().copied()).collect();
        declared.sort();
        declared.dedup();
        let sorts: Vec<String> = tasks.iter().map(|t| t.name.clone()).collect();
        tasks.push(PlannedTask {
            name: "tracks".into(),
            kind: &TRACKS,
            items: vec![],
            item_specs: vec![],
            inputs: declared,
            after: sorts,
            after_items: vec![],
            params: BTreeMap::from([
                ("layout".to_string(), canonical(&layout)?),
                (runs::RUNS_PARAM.to_string(), ranges.len().to_string()),
                (runs::PARAM_MEMORY.to_string(), join.to_string()),
            ]),
        });
        tasks.push(PlannedTask {
            name: "select".into(),
            kind: &SELECT,
            items: vec![],
            item_specs: vec![],
            inputs: vec![],
            after: vec!["tracks".into()],
            after_items: vec![],
            params: BTreeMap::from([
                (TIE_POINT_LIMIT.to_string(), block.tie_point_limit.to_string()),
                (runs::PARAM_MEMORY.to_string(), select.to_string()),
            ]),
        });
        Ok(Planned { tasks, complete: true })
    }
}

/// The canonical JSON of a task parameter.
fn canonical<T: Serialize>(value: &T) -> Result<String, StageError> {
    let text = to_canonical_json(value).map_err(|e| StageError::Invalid(e.to_string()))?;
    String::from_utf8(text).map_err(|e| StageError::Invalid(e.to_string()))
}

/// The checked parts of a product `matches`.
#[derive(Clone, Debug, PartialEq)]
pub struct Matches {
    pub pairs: PairList,
    pub tracks_name: ContentHash,
    pub tracks: Tracks,
    pub selection_name: ContentHash,
    pub selection: Selection,
}

/// A product `matches` without the observations of its tracks, which
/// [`MatchesTable::each_track`] reads in order: for a reader that must not hold them all
/// (C3's plan, pxc-jp5z).
#[derive(Clone, Debug, PartialEq)]
pub struct MatchesTable {
    pub pairs: PairList,
    pub tracks_name: ContentHash,
    pub tracks: TracksTable,
    pub selection_name: ContentHash,
    pub selection: Selection,
}

/// What takes the tracks one by one: the number of each and its observations.
type EachTrack<'a> = dyn FnMut(u32, &[Observation]) -> Result<(), TaskFailure> + 'a;

impl MatchesTable {
    /// Reads the observations in bounded parts and gives every track in order: its number and
    /// its observations, checked. The last part is checked at the end: what `each` made of the
    /// tracks counts only when this gives `Ok`.
    pub fn each_track(&self, store: &dyn ArtifactStore, each: &mut EachTrack<'_>) -> Result<(), TaskFailure> {
        let name = &self.tracks_name;
        let head = store.head(name, &BUDGET)?;
        let mut stream = self.tracks.observations();
        let mut failed: Option<TaskFailure> = None;
        let read = store.chunk_parts(name, &head, TracksTable::OBSERVATIONS, &BUDGET, &mut |bytes| {
            let fed = stream.feed(bytes, &mut |k, obs| {
                if failed.is_none() {
                    let checked = check_locations(&self.tracks.header, obs).map_err(wrong_input);
                    failed = checked.and_then(|()| each(k, obs)).err();
                }
            });
            if failed.is_none() {
                failed = fed.err().map(|e| content_error(name, e));
            }
            if failed.is_some() { Err(std::io::Error::other("a track was refused")) } else { Ok(()) }
        });
        if let Some(e) = failed {
            return Err(e);
        }
        read?;
        stream.finish().map_err(|e| content_error(name, e))
    }
}

/// Every observation names a location of its image.
fn check_locations(header: &TracksHeader, obs: &[Observation]) -> Result<(), String> {
    for o in obs {
        if header.images.get(o.image as usize).is_none_or(|i| o.location >= i.locations) {
            return Err("an observation names a location that its image does not have".into());
        }
    }
    Ok(())
}

impl Matches {
    /// The parts of the product agree, its observations included.
    fn check(&self) -> Result<(), String> {
        let tracks = (&self.tracks_name, &self.tracks.header, self.tracks.spans.len());
        check_product(&self.pairs, tracks, &self.selection)?;
        check_locations(&self.tracks.header, &self.tracks.observations)
    }
}

/// The parts of a product `matches` agree; its observations are checked where they are read
/// ([`check_locations`]).
fn check_product(
    pairs: &PairList,
    (tracks_name, header, tracks): (&ContentHash, &TracksHeader, usize),
    selection: &Selection,
) -> Result<(), String> {
    if selection.header.tracks != *tracks_name || selection.selected.len() != tracks {
        return Err("the selection is not of these tracks".into());
    }
    let listed: Vec<[ImageId; 2]> = header.pairs.iter().map(|p| [p.a, p.b]).collect();
    if listed != pairs.pairs {
        return Err("the pair outcomes are not those of the pair list".into());
    }
    if header.images.iter().map(|i| i.image).ne(pairs.images.iter().copied()) {
        return Err("the image table is not that of the pair list".into());
    }
    for p in &header.pairs {
        let verified = p.state == PairState::Verified;
        if verified != p.link.is_some()
            || verified != p.support.is_some()
            || (verified && p.verified.is_none())
        {
            return Err(format!("pair ({}, {}): its state, support, and link do not agree", p.a, p.b));
        }
        // A provisional link is a critical link with its graph evidence (M1-04); an accepted
        // link has none.
        if (p.link == Some(LinkState::Provisional)) != p.critical.is_some() {
            return Err(format!(
                "pair ({}, {}): its link state and its critical evidence do not agree",
                p.a, p.b
            ));
        }
    }
    Ok(())
}

/// The tracks of a product `matches` alone, with the checks that concern them: a reader of
/// the observations only (C12) skips the pair list and the selection, which make most of the
/// product's bytes (pxc-0pxo).
pub fn read_match_tracks(store: &dyn ArtifactStore, product: &ContentHash) -> Result<Tracks, TaskFailure> {
    let bytes = store.get(product, &BUDGET)?;
    let content = ProductContent::decode(product, &bytes).map_err(|e| wrong_input(e.to_string()))?;
    if content.product != INFO.output {
        return Err(wrong_input(format!("{product} is a {}, not a {}", content.product, INFO.output)));
    }
    let name = content
        .payloads
        .iter()
        .find(|p| p.role == TRACKS_ROLE)
        .map(|p| p.hash)
        .ok_or_else(|| wrong_input(format!("{product} has no {TRACKS_ROLE}")))?;
    let t = read_tracks(store, &name)?;
    check_locations(&t.header, &t.observations).map_err(wrong_input)?;
    Ok(t)
}

/// The names of the pair list, the tracks and the selection of a product `matches`.
fn product_parts(store: &dyn ArtifactStore, product: &ContentHash) -> Result<[ContentHash; 3], TaskFailure> {
    let bytes = store.get(product, &BUDGET)?;
    let content = ProductContent::decode(product, &bytes).map_err(|e| wrong_input(e.to_string()))?;
    if content.product != INFO.output {
        return Err(wrong_input(format!("{product} is a {}, not a {}", content.product, INFO.output)));
    }
    let role = |r: &str| {
        content
            .payloads
            .iter()
            .find(|p| p.role == r)
            .map(|p| p.hash)
            .ok_or_else(|| wrong_input(format!("{product} has no {r}")))
    };
    Ok([role(PAIRS_ROLE)?, role(TRACKS_ROLE)?, role(SELECTION_ROLE)?])
}

/// Reads and checks a product `matches`.
pub fn read_matches(store: &dyn ArtifactStore, product: &ContentHash) -> Result<Matches, TaskFailure> {
    let [pairs_name, tracks_name, selection_name] = product_parts(store, product)?;
    let m = Matches {
        pairs: read_pairs(store, &pairs_name)?,
        tracks_name,
        tracks: read_tracks(store, &tracks_name)?,
        selection_name,
        selection: read_selection(store, &selection_name)?,
    };
    m.check().map_err(wrong_input)?;
    Ok(m)
}

/// Reads and checks a product `matches` without its observations (what C3 binds).
pub fn read_matches_table(
    store: &dyn ArtifactStore,
    product: &ContentHash,
) -> Result<MatchesTable, TaskFailure> {
    let [pairs_name, tracks_name, selection_name] = product_parts(store, product)?;
    let head = store.head(&tracks_name, &BUDGET)?;
    let chunks = store.chunks(&tracks_name, &head, &TracksTable::chunks_of(&head), &BUDGET)?;
    let m = MatchesTable {
        pairs: read_pairs(store, &pairs_name)?,
        tracks_name,
        tracks: TracksTable::decode_chunks(&head, &chunks).map_err(|e| content_error(&tracks_name, e))?,
        selection_name,
        selection: read_selection(store, &selection_name)?,
    };
    let tracks = (&m.tracks_name, &m.tracks.header, m.tracks.spans.len());
    check_product(&m.pairs, tracks, &m.selection).map_err(wrong_input)?;
    Ok(m)
}

/// The tie-point limit of a product `matches` and the images that keep fewer tracks than it,
/// read from its selection payload alone (the product list names them; it does not read the
/// tracks).
pub fn below_limit(
    store: &dyn ArtifactStore,
    product: &ContentHash,
) -> Result<(u32, Vec<parallaxcraft_artifact::matches::ImageSelection>), TaskFailure> {
    let bytes = store.get(product, &BUDGET)?;
    let content = ProductContent::decode(product, &bytes).map_err(|e| wrong_input(e.to_string()))?;
    if content.product != INFO.output {
        return Err(wrong_input(format!("{product} is a {}, not a {}", content.product, INFO.output)));
    }
    let name = content
        .payloads
        .iter()
        .find(|p| p.role == SELECTION_ROLE)
        .map(|p| p.hash)
        .ok_or_else(|| wrong_input(format!("{product} has no {SELECTION_ROLE}")))?;
    let header = read_selection(store, &name)?.header;
    Ok((header.limit, header.images.into_iter().filter(|i| i.below_limit).collect()))
}

/// The components of the accepted graph: a provisional link joins no parts (sparse §5.4), and an
/// image with no accepted link is in none.
fn components(t: &Tracks) -> u64 {
    let accepted = || t.header.pairs.iter().filter(|p| p.link == Some(LinkState::Accepted));
    let mut parts = rescue::Parts::new(accepted().flat_map(|p| [p.a, p.b]));
    for p in accepted() {
        parts.join(p.a, p.b);
    }
    parts.count() as u64
}

impl StagePackage for MatchPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let block = Block::read(inputs)?;
        // A round with nothing to run goes on to the next at once, so the tasks so far tell
        // the round: none, features (and the pairs task unless by similarity), the global
        // descriptors with the pairs task, or pair tasks.
        let names = || inputs.tasks.iter().map(|t| t.name.as_str());
        // The rounds of the calibration-start sequence so far.
        let round_of = |prefix: &str| {
            (1..=FOCAL_ROUNDS).rev().find(|r| names().any(|n| n.starts_with(&format!("{prefix}{r}-"))))
        };
        let (searched, reverified) = (round_of("focal"), round_of("reverify"));
        if inputs.tasks.is_empty() {
            self.plan_features(inputs, &block)
        } else if names().any(|n| n.starts_with(&format!("{}-", REMATCH.groups))) {
            self.plan_tracks(inputs, &block)
        } else if names().any(|n| n == RESCUE_NAME) {
            self.plan_rescued(inputs, &block)
        } else if names().any(|n| n.starts_with(RESCUE_CHECK_PREFIX)) {
            self.plan_rescue_choice(inputs, &block)
        } else if names().any(|n| n == RESCUE_PROPOSE_NAME) {
            self.plan_rescue_checks(inputs, &block)
        } else if searched.is_some() || reverified.is_some() || names().any(|n| n.starts_with("verify-")) {
            match (searched.unwrap_or(0), reverified.unwrap_or(0)) {
                (0, 0) => self.plan_focal(inputs, &block, 1),
                (f, r) if r < f => self.plan_reverify(inputs, &block, f),
                (f, r) => self.plan_focal(inputs, &block, f.max(r) + 1),
            }
        } else if names().any(|n| n == "pairs") {
            self.plan_pairs(inputs, &block)
        } else {
            // Features only: the selection by similarity reads them.
            self.plan_after_features(inputs, &block)
        }
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let block = Block::read(inputs)?;
        let (pairs_name, list) = pair_list(inputs)?;
        if list.pairs.is_empty() {
            let reason = list.reason.clone().unwrap_or_else(|| pairs::FEWER_THAN_TWO.into());
            return Ok(Assembled::NoValidSolution { reason: format!("{reason}: there is no pair to match") });
        }
        let output = |name: &str| {
            task_named(inputs, name)
                .and_then(|t| t.output)
                .ok_or_else(|| StageError::Invalid(format!("the {name} task has no output")))
        };
        let (tracks_name, selection_name) = (output("tracks")?, output("select")?);
        let m = Matches {
            pairs: list,
            tracks_name,
            tracks: read_tracks(inputs.store, &tracks_name)?,
            selection_name,
            selection: read_selection(inputs.store, &selection_name)?,
        };
        m.check().map_err(|e| StageError::Invalid(format!("product check: {e}")))?;
        // The layout of this job: the published tracks must be the ones of its inputs.
        let expected = layout(inputs, &block, &m.pairs)?;
        if !same_tracks_inputs(&m.tracks.header, &expected) {
            return Err(StageError::Invalid(
                "product check: the tracks are not those of this job's results".into(),
            ));
        }
        if m.selection.header.limit != block.tie_point_limit {
            return Err(StageError::Invalid("product check: the selection is not of this limit".into()));
        }
        let t = &m.tracks;
        let count = |s: PairState| t.header.pairs.iter().filter(|p| p.state == s).count();
        let (verified, unresolved, absent) =
            (count(PairState::Verified), count(PairState::Unresolved), count(PairState::Absent));
        let absent_images = t.header.images.iter().filter(|i| i.features.is_none()).count();
        let verified_matches: u64 = t.header.pairs.iter().map(|p| u64::from(p.inliers)).sum();
        let usable = [
            ("images", t.header.images.len() as u64),
            ("images_with_features", (t.header.images.len() - absent_images) as u64),
            ("locations", t.header.images.iter().map(|i| u64::from(i.locations)).sum()),
            ("keypoints", t.header.images.iter().map(|i| u64::from(i.keypoints)).sum()),
            ("attempted_pairs", t.header.pairs.len() as u64),
            ("verified_pairs", verified as u64),
            ("unresolved_pairs", unresolved as u64),
            ("absent_pairs", absent as u64),
            ("verified_matches", verified_matches),
            ("rejected_matches", t.header.rejected),
            ("tracks", t.spans.len() as u64),
            ("observations", t.observations.len() as u64),
            ("selected_tracks", m.selection.header.kept),
            ("components", components(t)),
            ("weak_cuts", t.header.weak_cuts.len() as u64),
        ];
        let mut usable: Vec<(&str, u64)> = usable.into();
        // The counts of M1-04, when there is something to count.
        let provisional = t.header.pairs.iter().filter(|p| p.link == Some(LinkState::Provisional)).count();
        let starts = t.header.starts.iter().filter(|r| r.start().is_some()).count();
        for (key, n) in [
            ("guided_matches", t.header.pairs.iter().map(|p| u64::from(p.guided)).sum::<u64>()),
            ("provisional_links", provisional as u64),
            ("stationary_tracks", t.stationary.iter().filter(|s| **s).count() as u64),
            ("masked_matches", t.header.masked),
            ("focal_starts", starts as u64),
        ] {
            if n > 0 {
                usable.push((key, n));
            }
        }
        let left_out = block.inventory.left_out(&block.excluded);
        if left_out > 0 {
            usable.push(("excluded_images", left_out as u64));
        }
        let mut missing = BTreeMap::new();
        for (code, n) in [("absent_images", absent_images), ("absent_pairs", absent)] {
            if n > 0 {
                missing.insert(code.to_string(), n.to_string());
            }
        }
        let mut limits = Vec::new();
        // The exact re-match (sparse §5.4): the critical pairs it checked, and those it planned
        // that keep their first result, provisional and listed.
        let (checked, unchecked) = rematched(inputs);
        if !checked.is_empty() || !unchecked.is_empty() {
            usable.push(("rematched_pairs", checked.len() as u64));
        }
        if !unchecked.is_empty() {
            let listed: Vec<String> = unchecked.iter().map(|[a, b]| format!("{a}-{b}")).collect();
            limits.push(Limit {
                code: "critical_link_not_checked".into(),
                detail: format!(
                    "{} critical links were not checked by the exact search and stay provisional: {}",
                    unchecked.len(),
                    listed.join(" ")
                ),
            });
        }
        // The start records of the calibration-start sequence that are not a plain start.
        for r in &t.header.starts {
            let (code, what) = match r.state {
                FocalState::Start => continue,
                FocalState::Weak => ("weak_focal_start", "a weak start"),
                FocalState::NotDetermined => ("focal_length_not_determined", "focal length not determined"),
                FocalState::NoFocalLength if r.why == WHY_NOT_VERIFIED => {
                    ("focal_search_found_none", "keeps its metadata start, none")
                }
                FocalState::NoFocalLength => ("no_focal_length", "no focal length"),
            };
            limits.push(Limit {
                code: code.into(),
                detail: format!(
                    "sensor {}: {what} from the field-of-view search ({}; {})",
                    r.sensor, r.why, r.reason
                ),
            });
        }
        if block.local_contrast {
            let n = block.images().len();
            limits.push(Limit {
                code: "detection_on_cpu".into(),
                detail: format!(
                    "{n} images detect their features on the CPU: the GPU detector has no local contrast option"
                ),
            });
        }
        let low = t.header.images.iter().filter(|i| i.low_coverage).count();
        if low > 0 {
            limits.push(Limit {
                code: "low_coverage".into(),
                detail: format!("{low} images have key points on less than half of their valid area"),
            });
        }
        let empty = t.header.images.iter().filter(|i| i.features.is_some() && i.keypoints == 0).count();
        if empty > 0 {
            limits.push(Limit {
                code: "images_without_keypoints".into(),
                detail: format!("{empty} images have no valid key point and take no part in matching"),
            });
        }
        let below = m.selection.header.images.iter().filter(|i| i.below_limit).count();
        if below > 0 {
            limits.push(Limit {
                code: "below_tie_point_limit".into(),
                detail: format!("{below} images have fewer tracks than the tie-point limit"),
            });
        }
        if let Some(r) = &m.pairs.selection {
            // What a selective mode did (sparse §5.3): the largest pair count of one image, the
            // groups ordered by label, and the images with no position.
            usable.push(("most_pairs_per_image", u64::from(r.most_pairs)));
            if let Some(rescue) = &r.rescue {
                let added: BTreeSet<[ImageId; 2]> = rescue.added.iter().copied().collect();
                let verified =
                    |p: &&PairRecord| p.state == PairState::Verified && added.contains(&[p.a, p.b]);
                usable.push(("rescue_parts", rescue.parts));
                usable.push(("rescue_pairs", added.len() as u64));
                usable.push(("rescue_verified", t.header.pairs.iter().filter(verified).count() as u64));
            }
            for g in r.groups.iter().filter(|g| g.by == "label" && g.images.len() > 1) {
                limits.push(Limit {
                    code: "pair_order_by_label".into(),
                    detail: format!(
                        "{}: {} images in the natural order of their labels (not every image has a capture time)",
                        g.body,
                        g.images.len()
                    ),
                });
            }
            if !r.without_position.is_empty() {
                limits.push(Limit {
                    code: "images_without_position".into(),
                    detail: format!(
                        "{} images have no position, so pair selection by position gave them no pair",
                        r.without_position.len()
                    ),
                });
            }
        }
        let planned = (t.header.images.len() + t.header.pairs.len()) as u64;
        let mut content = ProductContent {
            product: INFO.output.into(),
            product_version: PRODUCT_VERSION,
            payloads: vec![
                RoleHash { role: PAIRS_ROLE.into(), hash: pairs_name },
                RoleHash { role: TRACKS_ROLE.into(), hash: tracks_name },
                RoleHash { role: SELECTION_ROLE.into(), hash: selection_name },
            ],
            inputs: inputs.reads.iter().map(|(r, h)| RoleHash { role: r.clone(), hash: *h }).collect(),
            frame: None,
            defines: vec![],
            solution_status: if missing.is_empty() {
                SolutionStatus::Complete
            } else {
                SolutionStatus::Partial
            },
            usable: usable.into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            items: ItemTally { planned, with_result: planned - (absent_images + absent) as u64, missing },
            limits,
        };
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

/// Registers the kernels of C2 (plans/fv/platform.md §3.6), the tolerant class until a
/// cross-platform test exists: the detector, the exact search and the rescue pass with their GPU
/// variant first (plans/speed.md §S4), the others with one CPU variant each.
pub fn register_kernels(registry: &mut KernelRegistry) -> Result<(), RegistryError> {
    registry.register(parallaxcraft_features::gpu::entry(2 << 30)?)?;
    registry.register(rescue::entry(2 << 30)?)?;
    let entries: [(&str, u32, u64); 7] = [
        (pairs::KERNEL_ID, pairs::KERNEL_VERSION, 64 << 20),
        (focal::KERNEL_ID, focal::KERNEL_VERSION, 512 << 20),
        (global::KERNEL_ID, global::KERNEL_VERSION, 256 << 20),
        (search::KERNEL_ID, search::KERNEL_VERSION, 256 << 20),
        (verify::KERNEL_ID, verify::KERNEL_VERSION, 64 << 20),
        (tracks::KERNEL_ID, tracks::KERNEL_VERSION, 2 << 30),
        (select::KERNEL_ID, select::KERNEL_VERSION, 512 << 20),
    ];
    for (id, version, memory) in entries {
        registry.register(KernelEntry {
            id: KernelId::new(id)?,
            version,
            class: NumericClass::Tolerant,
            variants: (id == search::KERNEL_ID)
                .then(search_gpu::variant)
                .into_iter()
                .chain([KernelVariant {
                    profile: ExecutionProfile::cpu(),
                    resources: ResourceRequest::cpu(memory),
                }])
                .collect(),
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact re-match (sparse §5.4): a pair matched again takes its new result; a re-match
    /// that ended with no result (skipped) leaves the first result, never no result.
    #[test]
    fn a_skipped_rematch_keeps_the_first_result() {
        let hash = |n: u8| ContentHash::from_bytes([n; 32]);
        let task = |name: &str, results: &[(&str, Result<u8, &str>)]| TaskOutcome {
            name: name.into(),
            items: results.iter().map(|(i, _)| i.to_string()).collect(),
            output: None,
            skip: None,
            segment: None,
            item_results: results
                .iter()
                .map(|(i, r)| ItemResult {
                    item: i.to_string(),
                    output: r.ok().map(hash),
                    error: r.err().map(str::to_string),
                })
                .collect(),
        };
        let first = task("verify-1-2", &[("1-2", Ok(1)), ("3-4", Ok(3)), ("5-6", Ok(5))]);
        let again = task("rematchverify-1-2", &[("1-2", Ok(2)), ("3-4", Err("skipped"))]);
        let by_item = |t: &TaskOutcome| -> BTreeMap<String, TaskOutcome> {
            t.items.iter().map(|i| (i.clone(), t.clone())).collect()
        };
        let (f, a) = (by_item(&first), by_item(&again));
        let v = Verifications {
            rematched: a.iter().map(|(k, t)| (k.as_str(), t)).collect(),
            rounds: vec![f.iter().map(|(k, t)| (k.as_str(), t)).collect()],
        };
        let id = ImageId;
        assert_eq!(v.latest_of(id(1), id(2)), Ok((hash(2), true)));
        assert_eq!(v.latest_of(id(3), id(4)), Ok((hash(3), false)));
        assert_eq!(v.latest_of(id(5), id(6)), Ok((hash(5), false)));
        assert_eq!(v.first(id(1), id(2)), Ok(hash(1)));
    }

    /// The rescue pass and the re-match plan from the view graph, capture order, similarity and
    /// metadata only, never from the poses of a partial model (sparse §5.3 "Rescue pass"): the
    /// stage binds the inventory alone, so the job graph has no loop through the orientation.
    #[test]
    fn rescue_never_uses_partial_poses() {
        assert_eq!(INFO.reads, ["c01"]);
    }

    /// The graph classified again after the rescue pairs and the re-match: a link the first graph
    /// held critical stays so with its evidence there; a link critical now keeps its new class.
    #[test]
    fn reclassification_keeps_earlier_critical_links() {
        let pair = |a: u64, b: u64| [ImageId(a), ImageId(b)];
        let held = [
            HeldLink { pair: pair(1, 2), critical: Critical::Bridge },
            HeldLink { pair: pair(3, 4), critical: Critical::LongLoop { hops: 3 } },
        ];
        let classes = vec![
            graph::LinkClass::Ordinary,
            graph::LinkClass::WeakCut { links: 2 },
            graph::LinkClass::Ordinary,
        ];
        let links = [pair(1, 2), pair(3, 4), pair(5, 6)];
        assert_eq!(
            with_held(classes, links.into_iter(), &held),
            [Some(Critical::Bridge), Some(Critical::WeakCut { links: 2 }), None]
        );
    }

    /// A verification takes its pairs heaviest first (ties by place) and returns each pair's
    /// result at its own place, on one thread and on several; a failure of one pair comes back.
    #[test]
    fn a_batch_runs_its_heaviest_parts_first_and_returns_them_by_place() {
        let order = heaviest_first([3, 9, 1, 9].into_iter());
        assert_eq!(order, [1, 3, 0, 2]);
        let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        let seen = std::sync::Mutex::new(Vec::new());
        let out = pool(1).install(|| {
            in_order(&order, |at| {
                seen.lock().unwrap().push(at);
                Ok(at * 10)
            })
        });
        assert_eq!(*seen.lock().unwrap(), order);
        assert_eq!(out.unwrap(), [0, 10, 20, 30]);
        let backwards: Vec<usize> = (0..200).rev().collect();
        let out = pool(4).install(|| in_order(&backwards, Ok));
        assert_eq!(out.unwrap(), (0..200).collect::<Vec<_>>());
        let failing =
            pool(4).install(|| in_order(&backwards, |at| if at == 7 { Err(bad_task("x")) } else { Ok(at) }));
        assert!(failing.is_err());
    }

    /// The match groups cover every pair once, in order, and keep both bounds: at most
    /// [`GROUP_PAIRS`] pairs, and distinct images of at most [`GROUP_FEATURE_BYTES`] unless a
    /// single pair is more (it is then a group of its own).
    #[test]
    fn match_groups_cover_the_pairs_within_their_bounds() {
        let all: Vec<[ImageId; 2]> =
            (1..=40).flat_map(|a| (a + 1..=40).map(move |b| [ImageId(a), ImageId(b)])).collect();
        // Images 7 and 8 are each past half the byte bound; the others small.
        let bytes = |i: ImageId| if i.0 == 7 || i.0 == 8 { GROUP_FEATURE_BYTES / 2 + 1 } else { 1 << 20 };
        let groups = match_groups(&all, bytes);
        let mut next = 0;
        for g in &groups {
            assert_eq!(g.start, next, "groups are consecutive and cover every pair once");
            next = g.end;
            let images: BTreeSet<ImageId> = all[g.clone()].iter().flatten().copied().collect();
            let held: u64 = images.iter().map(|&i| bytes(i)).sum();
            assert!(g.len() <= GROUP_PAIRS && !g.is_empty());
            assert!(held <= GROUP_FEATURE_BYTES || g.len() == 1, "{g:?} holds {held} bytes");
        }
        assert_eq!(next, all.len());
        let pair_78 = all.iter().position(|p| *p == [ImageId(7), ImageId(8)]).unwrap();
        assert!(groups.contains(&(pair_78..pair_78 + 1)), "the pair of the two large images is alone");
        assert!(match_groups(&[], bytes).is_empty());
    }

    /// The rate per megapixel reaches the automatic limit of the method (whose N is part of
    /// each feature task's parameters and reuse key); a number limit ignores it.
    #[test]
    fn the_rate_per_megapixel_reaches_the_automatic_limit() {
        let settings = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
        };
        let (_, f, _) = limits(&settings(&[])).unwrap();
        assert_eq!(f, FeatureLimit::Auto(1_000));
        let (_, f, _) =
            limits(&settings(&[(FEATURE_LIMIT, "auto"), (FEATURE_LIMIT_PER_MPX, "2500")])).unwrap();
        assert_eq!(f.of(4_000, 3_000), 30_000);
        let (_, f, _) = limits(&settings(&[(FEATURE_LIMIT, "7"), (FEATURE_LIMIT_PER_MPX, "2500")])).unwrap();
        assert_eq!(f, FeatureLimit::Count(7));
    }

    /// Every detection size the step's schema offers reaches the method as its own size (the
    /// size's text is in each features task's key), and the old word `double` is refused with
    /// the list of values (pxc-gume: the upscale is `2x`).
    #[test]
    fn every_detection_size_of_the_schema_reaches_the_method() {
        let spec = crate::info::C02.param(DETECTION_SIZE).unwrap();
        let words = match spec.kind {
            crate::info::ParamKind::Choice(words) => words,
            _ => &[],
        };
        assert_eq!(words.len(), 5, "size is a choice of five");
        for w in words {
            let settings = BTreeMap::from([(DETECTION_SIZE.to_string(), (*w).to_string())]);
            assert_eq!(limits(&settings).unwrap().0.text(), *w);
        }
        assert_eq!(DetectionSize::parse("2x"), Some(DetectionSize::Double));
        let old = BTreeMap::from([(DETECTION_SIZE.to_string(), "double".to_string())]);
        let err = limits(&old).unwrap_err().to_string();
        assert!(err.contains("2x, full, 1/2, 1/4, 1/8"), "{err}");
    }

    /// The detector has its GPU variant before its CPU kernel, the features task names it,
    /// and the two variants have different profile keys, the CPU's the plain `cpu` of every
    /// task before GPU variants (so a GPU and a CPU result never share a cache entry, and the
    /// CPU keys did not change; plans/speed.md §S3 "Variants and keys").
    #[test]
    fn the_detector_has_a_gpu_variant_with_its_own_key() {
        let mut registry = KernelRegistry::new();
        register_kernels(&mut registry).unwrap();
        let id = KernelId::new(parallaxcraft_features::sift::KERNEL_ID).unwrap();
        let entry = registry.get(&id).unwrap();
        let keys: Vec<String> = entry.variants.iter().map(|v| v.profile.key()).collect();
        assert_eq!(keys, ["gpu:gpu", "cpu"]);
        assert_eq!(FEATURES.gpu_kernel(), Some(parallaxcraft_features::sift::KERNEL_ID));
        assert!(entry.gpu_variant().is_some_and(|v| v.resources.gpu_memory_bytes > 0));
    }

    /// The search of the similarity modes follows the block size and is named in the pairs
    /// task's key (sparse §5.3): exact (the key of before) up to the limit, the approximate
    /// index past it; the task reads back the same search and refuses an index it does not know.
    #[test]
    fn the_similarity_search_follows_the_block_and_its_key() {
        let settings = BTreeMap::from([(PAIR_SELECTION.to_string(), "combined".to_string())]);
        let base = Pairing::of(&settings, PAIR_SELECTION).unwrap();
        for n in [pairs::EXACT_UP_TO, pairs::EXACT_UP_TO + 1] {
            let pairing = base.clone().for_block(n);
            let params = pairing.params();
            let key = &params[SIMILARITY_INDEX];
            if n <= pairs::EXACT_UP_TO {
                assert_eq!(key, "exact/1");
            } else {
                assert_eq!(*key, pairs::HNSW.key());
            }
            assert_eq!(Pairing::of(&params, PAIR_MODE_PARAM).unwrap(), pairing);
        }
        let mut params = base.for_block(1).params();
        let huge = parallaxcraft_match::hnsw::HnswParams { m: 4096, ..pairs::HNSW }.key();
        for bad in ["hnsw/1 m=16", "hnsw/2", &huge, "exact"] {
            params.insert(SIMILARITY_INDEX.to_string(), bad.to_string());
            assert!(Pairing::of(&params, PAIR_MODE_PARAM).is_err(), "{bad}");
        }
    }

    /// A pair file: two labels split by a comma (labels may hold spaces) or by white space;
    /// comment and blank lines skipped; anything else is refused with its line.
    #[test]
    fn a_pair_file_is_read_by_its_rules() {
        let id_of = |l: &str| match l {
            "IMG 1" => Some(ImageId(1)),
            "b" => Some(ImageId(2)),
            "c" => Some(ImageId(3)),
            _ => None,
        };
        let pairs = parse_pairs("# pairs\n\nIMG 1, b\n  c\tb \n", id_of).unwrap();
        assert_eq!(pairs, vec![[ImageId(1), ImageId(2)], [ImageId(3), ImageId(2)]]);
        for (text, says) in
            [("b\n", "line 1"), ("b c c\n", "not two"), ("b,x\n", "\"x\""), ("b b\n", "one image")]
        {
            let e = parse_pairs(text, id_of).unwrap_err();
            assert!(e.contains(says), "{text:?}: {e}");
        }
    }

    /// The trial switch of the match method changes the values it names and no other, and
    /// refuses what it does not know, so a mistyped trial never runs the default unnoticed.
    #[test]
    fn the_trial_match_method_changes_only_what_it_names() {
        let default = Method::default();
        assert_eq!(Method::trial(" ").unwrap(), default);
        let band = Method::trial("guided_search=band").unwrap();
        assert_eq!(band, Method { guided_tiles: false, ..default });
        let all =
            Method::trial("match_rule=mutual, pair_filter=none,geometric_cut=on,guided_search=band").unwrap();
        assert_eq!(
            all,
            Method { rule: search::Rule::Mutual, neighbours: false, cut: true, guided_tiles: false }
        );
        for bad in ["match_rule=both", "pair_filter", "geometric-cut=on", "guided_search=tiles,cut=on"] {
            assert!(Method::trial(bad).is_err(), "{bad}");
        }
    }
}
