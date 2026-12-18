//! Revisions and heads (plans/plan.md §3.4 "Revisions", "Publication").
//!
//! The state of a project is a chain of unchangeable revisions. A revision manifest lists the
//! blocks and refers to tables, product headers, and state results by hash; it names its
//! parent. It is stored once under `project/revisions/ab/<hash>.toml`, named by the plain hash of its
//! bytes. The current revision is the one of the newest accepted head. A head is a sequenced
//! record: the publication decision with its new revision, or with none (a publication into
//! the job result only).
//!
//! The stage packages add the fields of their setup and products; a manifest with a field this
//! build does not know is refused (`deny_unknown_fields`), never read in part.

use std::collections::BTreeMap;

use parallaxcraft_types::{
    CONFIDENCE_MAX_KEY, CONFIDENCE_THRESHOLD_KEY, ConfidenceFilter, ConfidenceThreshold, ContentHash,
    EXCLUDED_IMAGES_KEY, ExcludedImages, ThresholdError,
};
use serde::{Deserialize, Serialize};

/// The revision manifest format of this build: 2 holds the source roots in a table of root ids
/// (plans/fv/platform.md §3.4 "Relink"). Every other format is refused.
pub const REVISION_FORMAT: u32 = 2;

/// A path of a source file or folder, in the form of its platform: UTF-8 text when it is
/// valid Unicode, else the exact units of the platform (plans/plan.md §3.8 "File names", rule 7
/// of plans/fv/jobs.md §4.5): the bytes of a Unix path, the UTF-16 units of a Windows path
/// (which can hold an unpaired surrogate). A path in the form of another platform cannot be
/// held here: [`PathText::to_os`] gives `None`, and the caller reports it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PathText {
    Utf8(String),
    Bytes {
        /// The bytes of a Unix path, lower-case hex.
        unix_bytes_hex: String,
    },
    Wide {
        /// The UTF-16 units of a Windows path, four lower-case hex digits each.
        windows_utf16_hex: String,
    },
}

/// The values of `width` hex digits each; `None` for a text that is not that.
#[cfg(any(unix, windows))]
fn from_hex(hex: &str, width: usize) -> Option<Vec<u32>> {
    if !hex.len().is_multiple_of(width) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    hex.as_bytes()
        .chunks(width)
        .map(|unit| u32::from_str_radix(std::str::from_utf8(unit).ok()?, 16).ok())
        .collect()
}

impl PathText {
    /// The text form of a path.
    pub fn from_os(path: &std::ffi::OsStr) -> Self {
        if let Some(s) = path.to_str() {
            return PathText::Utf8(s.to_string());
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            PathText::Bytes { unix_bytes_hex: path.as_bytes().iter().map(|b| format!("{b:02x}")).collect() }
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            PathText::Wide { windows_utf16_hex: path.encode_wide().map(|u| format!("{u:04x}")).collect() }
        }
        // No platform paths here (wasm32): the encoded bytes, which only a Unix build gives back.
        #[cfg(not(any(unix, windows)))]
        {
            PathText::Bytes {
                unix_bytes_hex: path.as_encoded_bytes().iter().map(|b| format!("{b:02x}")).collect(),
            }
        }
    }

    /// The path again, exactly; `None` for a path of another platform or a damaged text.
    pub fn to_os(&self) -> Option<std::ffi::OsString> {
        match self {
            PathText::Utf8(s) => Some(s.into()),
            #[cfg(unix)]
            PathText::Bytes { unix_bytes_hex } => {
                use std::os::unix::ffi::OsStringExt;
                let bytes = from_hex(unix_bytes_hex, 2)?;
                Some(std::ffi::OsString::from_vec(
                    bytes.into_iter().filter_map(|b| u8::try_from(b).ok()).collect(),
                ))
            }
            #[cfg(windows)]
            PathText::Wide { windows_utf16_hex } => {
                use std::os::windows::ffi::OsStringExt;
                let units = from_hex(windows_utf16_hex, 4)?;
                let wide: Vec<u16> = units.into_iter().filter_map(|u| u16::try_from(u).ok()).collect();
                Some(std::ffi::OsString::from_wide(&wide))
            }
            _ => None,
        }
    }
}

/// A source root of the project (plans/plan.md §3.4 "Source images stay where they are",
/// D14.11): an id and its mapping, the folder's path and the stored identity of the directory
/// that the edit opened. A root is identified by its id, never by its path: access to it comes
/// back only when the path names the same directory by that identity. The mapping of an id
/// never changes; a relink to another folder makes a new id.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRootEntry {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub id: u64,
    /// The folder (absolute).
    pub path: PathText,
    /// The stored identity in its text form (`<volume>:<file>:<created>`, hex, hex, decimal ns or
    /// `-`).
    pub identity: String,
}

/// A folder of source images that a setup edit added to a block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceFolder {
    /// The root id ([`Revision::roots`]).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub root: u64,
    /// The files in it, relative to it, sorted; empty for the whole folder.
    pub files: Vec<PathText>,
}

/// A product in a revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductEntry {
    /// The persistent product id.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub id: u64,
    /// The product kind (`stub.c2`, `dense_cloud`, ...).
    pub kind: String,
    /// `block`, or `component:<id>`.
    pub scope: String,
    /// The product header container.
    pub header: ContentHash,
    /// Current for its kind and scope.
    pub current: bool,
    /// Why it is out of date, when it is.
    pub out_of_date: Option<String>,
    /// The job that published it.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub job: u64,
}

/// A project-state result of a job step (for example the model frame of C4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateEntry {
    /// The artifact that holds the state.
    pub value: ContentHash,
    /// The job that published it.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub job: u64,
}

/// An explicit user choice of the current product of a kind (`products.make_current`; plans/plan.md
/// §3.4 "Publication"): the chosen product and the edit that chose it. A job whose pinned
/// revision holds another choice of the kind (or none) was requested before this choice: its
/// product of that kind does not become current.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChosenProduct {
    /// The product id ([`ProductEntry::id`]).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub product: u64,
    /// The operation of the edit that chose it: two choices of one product are two choices.
    pub op: String,
}

/// A block of a revision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub id: u64,
    pub label: String,
    /// Source folders, in the order they were added.
    #[serde(default)]
    pub sources: Vec<SourceFolder>,
    /// Saved settings of setup edits, by key (for example `dense.confidence_threshold`).
    #[serde(default)]
    pub settings: BTreeMap<String, toml::Value>,
    /// Project-state results, by kind (for example `model_frame`).
    #[serde(default)]
    pub state: BTreeMap<String, StateEntry>,
    /// Products, in the order they were published.
    #[serde(default)]
    pub products: Vec<ProductEntry>,
    /// The explicit user choices of a current product, by product kind.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub chosen: BTreeMap<String, ChosenProduct>,
}

impl Block {
    /// The confidence threshold that the user saved, or none when none is saved. A saved value
    /// that is not a threshold is an error, never the default (the revision is damaged).
    pub fn saved_confidence_threshold(&self) -> Result<Option<ConfidenceThreshold>, ThresholdError> {
        self.saved_bound(CONFIDENCE_THRESHOLD_KEY)
    }

    /// The saved upper bound of the confidence filter (C7), or none: no upper bound.
    pub fn saved_confidence_max(&self) -> Result<Option<ConfidenceThreshold>, ThresholdError> {
        self.saved_bound(CONFIDENCE_MAX_KEY)
    }

    /// The effective confidence filter: the effective minimum and the saved maximum. The point
    /// export and the cloud view read it; the surface reads only the minimum.
    pub fn effective_confidence_filter(&self) -> Result<ConfidenceFilter, ThresholdError> {
        ConfidenceFilter::new(self.effective_confidence_threshold()?, self.saved_confidence_max()?)
    }

    fn saved_bound(&self, key: &str) -> Result<Option<ConfidenceThreshold>, ThresholdError> {
        let Some(value) = self.settings.get(key) else {
            return Ok(None);
        };
        match value {
            toml::Value::String(text) => ConfidenceThreshold::from_text(text).map(Some),
            other => Err(ThresholdError::NotANumber(other.to_string())),
        }
    }

    /// The effective confidence threshold of this block: the saved one, else the default. This
    /// is the one function that consumers (patch selection, the height field, the point export)
    /// read, from the pinned revision at planning.
    pub fn effective_confidence_threshold(&self) -> Result<ConfidenceThreshold, ThresholdError> {
        Ok(self.saved_confidence_threshold()?.unwrap_or(ConfidenceThreshold::DEFAULT))
    }

    /// The images the user excluded, by label (an array of labels; none saved: none excluded).
    /// A saved value that is not that is an error, never "none excluded" (the revision is
    /// damaged).
    pub fn excluded_images(&self) -> Result<ExcludedImages, String> {
        let Some(value) = self.settings.get(EXCLUDED_IMAGES_KEY) else {
            return Ok(ExcludedImages::default());
        };
        let damaged = || format!("the saved {EXCLUDED_IMAGES_KEY} is not a list of image labels");
        let list = value.as_array().ok_or_else(damaged)?;
        let labels = list.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(damaged));
        ExcludedImages::new(labels.collect::<Result<Vec<_>, _>>()?)
    }

    /// Saves the excluded images: the setting is removed when the set is empty, so a block
    /// with no excluded image is the block it was before any exclusion.
    pub fn set_excluded_images(&mut self, set: &ExcludedImages) {
        if set.is_empty() {
            self.settings.remove(EXCLUDED_IMAGES_KEY);
        } else {
            let list = set.labels().map(|l| toml::Value::String(l.to_string())).collect();
            self.settings.insert(EXCLUDED_IMAGES_KEY.into(), toml::Value::Array(list));
        }
    }

    /// The current product of a kind and scope.
    pub fn current_product(&self, kind: &str, scope: &str) -> Option<&ProductEntry> {
        self.products.iter().find(|p| p.current && p.kind == kind && p.scope == scope)
    }
}

/// A revision manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Revision {
    pub format: u32,
    pub parent: Option<ContentHash>,
    /// The request that made it (or `creation`).
    pub made_by: String,
    /// The source roots, by id. A root is never removed, so a new id is never one that a
    /// retained revision uses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub roots: Vec<SourceRootEntry>,
    pub blocks: Vec<Block>,
}

/// A manifest of a format this build does not know, or a damaged one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RevisionError {
    #[error("the revision manifest format {0} is not known to this build")]
    UnknownFormat(i64),
    #[error("{0}")]
    Damaged(String),
}

impl Revision {
    /// Reads a manifest of [`REVISION_FORMAT`]; the format is checked first, so another one is
    /// named as such, never read in part.
    pub fn parse(text: &str) -> Result<Self, RevisionError> {
        let value: toml::Table = toml::from_str(text).map_err(|e| RevisionError::Damaged(e.to_string()))?;
        match value.get("format").and_then(toml::Value::as_integer) {
            Some(f) if f == i64::from(REVISION_FORMAT) => {
                toml::from_str(text).map_err(|e| RevisionError::Damaged(e.to_string()))
            }
            Some(other) => Err(RevisionError::UnknownFormat(other)),
            None => Err(RevisionError::Damaged("the manifest has no format".into())),
        }
    }

    /// A source root by id.
    pub fn root(&self, id: u64) -> Option<&SourceRootEntry> {
        self.roots.iter().find(|r| r.id == id)
    }

    /// The path of a source folder of a block, through its root id.
    pub fn folder_path(&self, folder: &SourceFolder) -> Option<&PathText> {
        self.root(folder.root).map(|r| &r.path)
    }

    /// The root id for `path` with the stored identity `identity`: a root of the table with the
    /// same mapping, else a new one (the next id).
    pub fn root_for(&mut self, path: PathText, identity: String) -> u64 {
        if let Some(r) = self.roots.iter().find(|r| r.path == path && r.identity == identity) {
            return r.id;
        }
        let id = self.roots.iter().map(|r| r.id).max().unwrap_or(0) + 1;
        self.roots.push(SourceRootEntry { id, path, identity });
        id
    }

    /// The revision of a new project: one empty block.
    pub fn initial(made_by: &str) -> Self {
        Self {
            format: REVISION_FORMAT,
            parent: None,
            made_by: made_by.to_string(),
            roots: Vec::new(),
            blocks: vec![Block {
                id: 1,
                label: "Block 1".into(),
                sources: Vec::new(),
                settings: BTreeMap::new(),
                state: BTreeMap::new(),
                products: Vec::new(),
                chosen: BTreeMap::new(),
            }],
        }
    }

    /// A child of this revision, made by `made_by`, with the same content.
    pub fn child(&self, own_hash: ContentHash, made_by: &str) -> Self {
        Self { format: REVISION_FORMAT, parent: Some(own_hash), made_by: made_by.to_string(), ..self.clone() }
    }

    /// The project settings live in block 1 (one value per project, with no product id).
    pub const SETTINGS_BLOCK: u64 = 1;

    /// The effective confidence filter of this revision: the minimum (always present) and the
    /// saved maximum.
    pub fn effective_confidence_filter(&self) -> Result<ConfidenceFilter, ThresholdError> {
        self.block(Self::SETTINGS_BLOCK).map_or(
            Ok(ConfidenceFilter::from(ConfidenceThreshold::DEFAULT)),
            Block::effective_confidence_filter,
        )
    }

    /// The effective confidence threshold of this revision (always present).
    pub fn effective_confidence_threshold(&self) -> Result<ConfidenceThreshold, ThresholdError> {
        self.block(Self::SETTINGS_BLOCK)
            .map_or(Ok(ConfidenceThreshold::DEFAULT), Block::effective_confidence_threshold)
    }

    /// A block by id.
    pub fn block(&self, id: u64) -> Option<&Block> {
        self.blocks.iter().find(|b| b.id == id)
    }

    /// A block by id, to change.
    pub fn block_mut(&mut self, id: u64) -> Option<&mut Block> {
        self.blocks.iter_mut().find(|b| b.id == id)
    }
}

/// A head record: a publication decision, with its new revision or with none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadRecord {
    /// The new current revision; none for a publication into the job result only.
    pub revision: Option<ContentHash>,
    /// The decision, in the schema of the job system (opaque here).
    #[serde(default)]
    pub decision: toml::Table,
}
