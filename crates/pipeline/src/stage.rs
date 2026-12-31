//! The plug-in point of a stage package (plans/plan.md §4.3 "Plan task", "Commit"; the bead
//! MVP-00 part 2.5). A package supplies:
//!
//! 1. [`StageInfo`]: its id, step kind, the stages it reads, and its output kind;
//! 2. its task kinds ([`crate::task::TaskKind`]) with their full contract;
//! 3. [`StagePackage::plan`]: the split (the frozen stage plan), possibly in rounds when a
//!    plan task must run first (ingest lists the sources, then reads them);
//! 4. [`StagePackage::assemble`]: the output checks and the canonical content of its result
//!    (a product, a state result, or a staged export), from the committed task outputs.
//!
//! The framework and the job system do the rest: plan records, grants, retries, commits,
//! publication, progress. A package never writes project state and never writes to a user
//! path: the host publishes.
//!
//! **Chains of segments** (plans/fv/jobs.md §4.3; reconstruction and adjustment). A planned
//! task whose kind gives [`crate::task::TaskKind::chain_length`] starts a chain named by its
//! local name; it is segment 1. Each segment writes [`put_segment`]: the chain status and its
//! state. The job system adds segment k + 1 (local name `<chain>/<k + 1>`) after segment k
//! commits with `continue`, and gives it the state of segment k as its last input. Another
//! task that names the chain in `after` waits for its `done` and reads only the end state.
//! [`chain_ends`] gives the last segment of each chain to a later planning round and to
//! `assemble`, which decides what `done` means for the result (`converged` publishes;
//! `stalled`, `singular`, and `maximum_length` are unsuccessful ends of the chain, not task
//! failures: plans/plan.md §4.3 "No valid solution is not a pause").

use std::collections::BTreeMap;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::{ContainerWriter, ReferenceKind};
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ChainStatus, ContentHash, ItemResult, ItemSpec};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub use crate::info::{StageInfo, StepKind};
use crate::task::{TaskFailure, TaskKind};

/// A source folder of the block, as the pinned revision holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRoot {
    /// The absolute path (UTF-8) that the root id maps to.
    pub root: String,
    /// The stored identity of the folder (its text form,
    /// [`parallaxcraft_store::source::identity_text`]).
    pub identity: String,
    /// The files of the folder that the block holds, relative, with `/`; empty for the whole
    /// folder.
    pub files: Vec<String>,
}

/// A planned task, with ids local to the stage.
#[derive(Clone, Debug)]
pub struct PlannedTask {
    /// The local name (`read-3`): `[a-z0-9._-]`.
    pub name: String,
    pub kind: &'static dyn TaskKind,
    pub items: Vec<String>,
    /// Of a batch whose kind declares its items independent computations: the key material of
    /// each of `items`, in order (plans/fv/jobs.md §4.3 "Item keys inside batches"). Each item
    /// then has its own key and result ([`put_items`]); empty for any other task.
    pub item_specs: Vec<ItemSpec>,
    pub inputs: Vec<ContentHash>,
    /// Local names of tasks of the same stage whose outputs it reads.
    pub after: Vec<String>,
    /// Items of batches of the same stage whose outputs it reads, as (local name, item), bound
    /// after the outputs of `after`: the item's own output, never the batch's manifest, so the
    /// task's key does not change with another batch membership.
    pub after_items: Vec<(String, String)>,
    pub params: BTreeMap<String, String>,
}

/// The result of one planning round.
#[derive(Clone, Debug, Default)]
pub struct Planned {
    pub tasks: Vec<PlannedTask>,
    /// No more rounds: the plan is complete.
    pub complete: bool,
}

/// A task of the stage, as the job ledger has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskOutcome {
    /// The local name (a half of a split batch has a suffix).
    pub name: String,
    pub items: Vec<String>,
    /// The committed output; `None` for a skip.
    pub output: Option<ContentHash>,
    /// The skip code, if skipped.
    pub skip: Option<String>,
    /// For a segment of a chain: the chain, the index, and the committed chain status. The
    /// local name of segment k is `<chain>/<k>`.
    pub segment: Option<SegmentOutcome>,
    /// Of a batch with item specs: the result of each item (an output or a declared error), from
    /// its commit, its cache hit, or its item hit; empty for any other task.
    pub item_results: Vec<ItemResult>,
}

impl TaskOutcome {
    /// The result of one item of the task: `Ok` with its output, `Err` with its error code or
    /// why it has none.
    pub fn item(&self, item: &str) -> Result<ContentHash, String> {
        match self.item_results.iter().find(|r| r.item == item) {
            Some(ItemResult { output: Some(o), .. }) => Ok(*o),
            Some(ItemResult { error: Some(code), .. }) => Err(code.clone()),
            _ => Err(self.skip.clone().unwrap_or_else(|| "no_result".into())),
        }
    }
}

/// What the job system's item index tells a stage while it plans (plans/fv/jobs.md §4.3 "Item
/// keys inside batches"): whether an item, computed by a kind from these inputs, has a committed
/// result of another batch that the job may bind. A hint only: a stage plans such an item as a
/// batch of its own, and the lookup before its first attempt checks the result (an item hit) or
/// computes it.
pub trait ItemReuse: Sync + std::fmt::Debug {
    /// `inputs` are the item's declared inputs, in order.
    fn reusable(&self, kind: &'static dyn TaskKind, item: &ItemSpec, inputs: &[ContentHash]) -> bool;
}

/// No item index: nothing is reusable.
#[derive(Debug)]
pub struct NoItemReuse;

impl ItemReuse for NoItemReuse {
    fn reusable(&self, _kind: &'static dyn TaskKind, _item: &ItemSpec, _inputs: &[ContentHash]) -> bool {
        false
    }
}

/// The container kind of the committed item manifest of a batch with item specs.
pub const ITEMS_KIND: &str = "batch.items";

/// The output of a batch with item specs: the result of each of its items, in order (plans/fv/
/// jobs.md §4.3 "Item keys inside batches"). Its reference list names each item output as a
/// reference whose bytes are needed, so the clean-up keeps the items of a batch it keeps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemManifest {
    pub items: Vec<ItemResult>,
}

/// Publishes the item manifest of a batch: its output.
pub fn put_items(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    items: Vec<ItemResult>,
) -> Result<ContentHash, TaskFailure> {
    put_packed_items(store, scope, items, Vec::new())
}

/// Publishes the item manifest of a batch with the bytes of its item outputs in it, `packed`
/// (each name with its encoded bytes): one publication for the batch, its flushes paid once
/// (plans/fv/platform.md §3.4 "Pack files"). Each item keeps its own name; the store reads it
/// from its range in the manifest.
pub fn put_packed_items(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    items: Vec<ItemResult>,
    packed: Vec<(ContentHash, Vec<u8>)>,
) -> Result<ContentHash, TaskFailure> {
    let manifest = ItemManifest { items };
    let names = Names::needs(manifest.items.iter().filter_map(|r| r.output));
    put_json_packed(store, scope, ITEMS_KIND, &manifest, &names, packed)
}

/// Reads an item manifest, checked.
pub fn read_items(store: &dyn ArtifactStore, name: &ContentHash) -> Result<ItemManifest, TaskFailure> {
    get_json(store, name, ITEMS_KIND)
}

/// A segment of a chain, as the job ledger has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentOutcome {
    pub chain: String,
    pub index: u32,
    /// The chain status of the committed state.
    pub status: Option<ChainStatus>,
}

/// The end of a chain: its last segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainEnd {
    pub chain: String,
    /// The number of segments that ran.
    pub segments: u32,
    /// The state of the last segment, when it committed.
    pub state: Option<ContentHash>,
    /// Its chain status: `done` with the reason, or `continue` while the chain runs.
    pub status: Option<ChainStatus>,
}

/// The last segment of each chain of the stage, by chain identity. The commit step of a stage
/// reads these, never a segment before the end (plans/fv/jobs.md §4.3).
pub fn chain_ends(tasks: &[TaskOutcome]) -> BTreeMap<String, ChainEnd> {
    let mut ends: BTreeMap<String, ChainEnd> = BTreeMap::new();
    for (t, s) in tasks.iter().filter_map(|t| t.segment.as_ref().map(|s| (t, s))) {
        let end = ChainEnd { chain: s.chain.clone(), segments: s.index, state: t.output, status: s.status };
        match ends.get(&s.chain) {
            Some(e) if e.segments >= s.index => {}
            _ => {
                ends.insert(s.chain.clone(), end);
            }
        }
    }
    ends
}

/// The container kind of a segment state envelope.
pub const SEGMENT_KIND: &str = "segment.state";

/// The output of a segment task: the chain status and the method's own state artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentState {
    pub status: ChainStatus,
    /// The state that the next segment reads (poses, calibration, points, solver state).
    pub state: ContentHash,
}

/// Publishes the output of a segment: the envelope with the chain status and the state.
pub fn put_segment(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    status: ChainStatus,
    state: ContentHash,
) -> Result<ContentHash, TaskFailure> {
    put_json(store, scope, SEGMENT_KIND, &SegmentState { status, state }, &Names::needs([state]))
}

/// Reads a segment output, checked.
pub fn read_segment(store: &dyn ArtifactStore, name: &ContentHash) -> Result<SegmentState, TaskFailure> {
    get_json(store, name, SEGMENT_KIND)
}

/// What a stage reads.
#[derive(Debug)]
pub struct StageInputs<'a> {
    pub store: &'a dyn ArtifactStore,
    /// The bound result of each stage it reads, by package id: a product header, a state
    /// value, or (for exports) the product header it exports.
    pub reads: &'a BTreeMap<String, ContentHash>,
    /// The step's own typed parameters and the saved settings it reads, in canonical text.
    pub settings: &'a BTreeMap<String, String>,
    /// The source folders of the block in the pinned revision.
    pub sources: &'a [SourceRoot],
    /// The tasks of this stage so far (for a later planning round, and for assembly).
    pub tasks: &'a [TaskOutcome],
    /// The current product of this stage's own output kind in the pinned revision, if there
    /// is one: a stage whose method keeps identities from run to run (ingest: image ids,
    /// labels, sensors) reads it. It is an input like the others, never the head. It is part of
    /// the stage key only where the package says so ([`StagePackage::keyed_current`]: a
    /// continued orientation, whose result follows from its base); another stage may use it only
    /// for coverage reuse (plans/plan.md §4.3), whose result equals a new computation.
    pub current: Option<ContentHash>,
    /// The item index of the job system: which items have a committed result of another batch
    /// ([`ItemReuse`]); a stage plans those as batches of their own.
    pub items: &'a dyn ItemReuse,
    /// The full budget of the node that runs the tasks (memory, and GPU memory when it offers
    /// a GPU): a stage sizes its split by it (plans/fv/jobs.md §4.3 "Memory bound", §4.7), never
    /// by the machine it plans on. The planned tasks' parameters carry the sizes, so a lower
    /// budget gives other tasks.
    pub budget: parallaxcraft_types::Resources,
}

pub use crate::info::DESTINATION;

/// The summary of a checked export set, in the outcome of the export task
/// ([`crate::stages::export_set::ExportOutcome`]), which the result object shows
/// (plans/fv/formats.md §7.2, "Usable-content counts of the result"; the result of every
/// geometry export states its frame and shift).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportSummary {
    /// The checked files: name inside the destination, and the hash of its bytes at the staging
    /// place.
    pub files: Vec<(String, ContentHash)>,
    /// Usable-content counts.
    pub counts: BTreeMap<String, u64>,
    /// What a reader of the files must know, and every loss.
    pub warnings: Vec<String>,
    /// Facts of the result: frame, shift, component, refusals of a part.
    pub facts: BTreeMap<String, String>,
}

/// A staged export file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportFile {
    /// The file name inside the destination (single-file exports: the destination itself,
    /// given as an empty name).
    pub name: String,
    /// The plain hash of its checked bytes, written at the staging place of the step.
    pub hash: ContentHash,
}

/// The checked result of a stage.
#[derive(Clone, Debug, PartialEq)]
pub enum Assembled {
    /// A product: its header container is published in the store.
    Product { header: ContentHash, content: Box<ProductContent> },
    /// A project-state result.
    State { kind: String, value: ContentHash },
    /// A staged export, written at the staging place of its step: the engine checks it there and
    /// publishes it to the user path. `limits`: the limits of a
    /// `partial` input; the stage then ends `partial` after the publication, never `ok`.
    Export { files: Vec<ExportFile>, limits: Vec<String> },
    /// A valid end with no valid result (`no_valid_solution`).
    NoValidSolution { reason: String },
}

/// A stage that cannot plan or assemble.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StageError {
    /// Bytes that the stage needs cannot be read (storage rules apply; not a failed check).
    #[error("an input is not available: {0}")]
    Unavailable(String),
    /// An input or parameter that the stage cannot use.
    #[error("the stage cannot use its input: {0}")]
    Invalid(String),
    /// A unit of its work does not fit the node's budget even at its smallest
    /// ([`crate::sizing::fit`]): the job pauses with the memory needed before any grant of the
    /// stage (plans/fv/jobs.md §4.12 "Preflight"), never with a task planned over the budget.
    #[error("the stage needs {} MiB of memory for a task: {detail}", need >> 20)]
    Shortfall { need: u64, detail: String },
    /// The request needs a smaller problem than one lattice gives at the requested resolution
    /// (the surface: the octree's finest cell in the work volume, plans/fv/dense.md §5.11): the
    /// job pauses before the stage's tasks with the resolution that is possible and the offers,
    /// each a new request (plans/plan.md §3.5), never a coarser result under the requested name.
    #[error("{0}")]
    SmallerProblem(String),
}

impl From<TaskFailure> for StageError {
    fn from(e: TaskFailure) -> Self {
        StageError::Unavailable(e.to_string())
    }
}

/// A stage package.
pub trait StagePackage: Send + Sync + std::fmt::Debug {
    fn info(&self) -> &'static StageInfo;

    /// The task kinds of the package.
    fn kinds(&self) -> &'static [&'static dyn TaskKind];

    /// It lists and reads the source folders of the block (ingest). That input is the live
    /// folder, which no key pins, so the stage never reuses an earlier result: a second run
    /// lists and reads again (plans/fv/jobs.md §4.3 "Stage reuse", §4.4).
    fn reads_sources(&self) -> bool {
        false
    }

    /// Under these settings the stage reads its current product as an input of its result
    /// ([`StageInputs::current`]): the stage key then holds it (C3 `start` = `continue`).
    fn keyed_current(&self, _settings: &BTreeMap<String, String>) -> bool {
        false
    }

    /// The hash that a reader of the published result `result` binds (its task inputs, its
    /// header and its stage key take this): the result itself, or for ingest its inventory
    /// payload, which holds no source location, so a relink to the same bytes keeps the keys
    /// of every reader (plans/plan.md §8.2 "Cache").
    fn read_key(&self, store: &dyn ArtifactStore, result: ContentHash) -> Result<ContentHash, StageError> {
        let _ = store;
        Ok(result)
    }

    /// Its result holds source paths (an export of camera files names the photos): it binds the
    /// results it reads as they are, so a relink gives it a new key.
    fn writes_source_locations(&self) -> bool {
        false
    }

    /// One planning round: called when the stage starts, and again after every task of the
    /// rounds before has its end, until it returns `complete`.
    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError>;

    /// The bytes the stage's layers write to the project store, when the stage declares them
    /// (plans/fv/jobs.md §4.12 "Preflight"; the dense stages): from its own plan once that
    /// exists, else a provisional count from its bound inputs. `None`: nothing declared (the
    /// estimate prices the stage from measured speeds).
    fn storage(&self, inputs: &StageInputs<'_>) -> Option<parallaxcraft_types::DeclaredStorage> {
        let _ = inputs;
        None
    }

    /// The memory that the smallest task of the stage needs on any node, known from the step's
    /// settings and the sizes the job knows before the stage is planned (plans/fv/jobs.md §4.12
    /// "Preflight": the memory of stages not yet planned): a job whose later stage cannot fit the
    /// node is refused before the stages before it run, not after them. A floor: never more than
    /// the stage's tasks declare once it is planned. `None`: nothing declared (the stage is
    /// checked when it is planned; a stage declares it from what a real image list told).
    fn least_memory(&self, settings: &BTreeMap<String, String>, known: &KnownSizes) -> Option<u64> {
        let _ = (settings, known);
        None
    }

    /// Checks the committed outputs and gives the result (the long checks; the host checks the
    /// job state again in the sequenced step).
    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError>;
}

/// What a job knows of its sizes before a stage is planned, for [`StagePackage::least_memory`]:
/// `None` where it is not known yet (the photos once the image list is made).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownSizes {
    /// The sides of the largest and of the smallest photo of the image list (by pixels).
    pub largest_photo: Option<(u32, u32)>,
    pub smallest_photo: Option<(u32, u32)>,
    /// The level of the depth maps the job makes or reads (0: the photo's size, 1: half its
    /// side), from the settings of its depth step.
    pub depth_level: Option<u32>,
}

impl KnownSizes {
    /// The pixels of a map of a photo of `sides` at the depth level, at least (each side
    /// rounded down).
    pub fn map_pixels(&self, sides: Option<(u32, u32)>) -> Option<u64> {
        let (w, h) = sides?;
        let level = self.depth_level?.min(31);
        Some(u64::from(w >> level) * u64::from(h >> level))
    }
}

/// The stored artifacts that a JSON value names, by what its readers need of them (plans/fv/
/// platform.md §3.4): `needs` the bytes (clean-up keeps them while it keeps the value) or names
/// them for `provenance` only (clean-up keeps nothing for them). Source content hashes and keys
/// are no artifacts and are not named here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Names {
    pub needs: Vec<ContentHash>,
    pub provenance: Vec<ContentHash>,
}

impl Names {
    /// A value that names no stored artifact.
    pub const NONE: Names = Names { needs: Vec::new(), provenance: Vec::new() };

    /// A value whose readers need the bytes of `hashes`.
    pub fn needs(hashes: impl IntoIterator<Item = ContentHash>) -> Self {
        Names { needs: hashes.into_iter().collect(), provenance: Vec::new() }
    }

    /// A value that names `hashes` for provenance only.
    pub fn provenance(hashes: impl IntoIterator<Item = ContentHash>) -> Self {
        Names { needs: Vec::new(), provenance: hashes.into_iter().collect() }
    }

    /// These names, and `hashes` for provenance.
    #[must_use]
    pub fn and_provenance(mut self, hashes: impl IntoIterator<Item = ContentHash>) -> Self {
        self.provenance.extend(hashes);
        self
    }

    /// These names and those of `other`.
    #[must_use]
    pub fn and(mut self, other: Names) -> Self {
        self.needs.extend(other.needs);
        self.provenance.extend(other.provenance);
        self
    }

    /// Writes the names into the reference list of `writer`; a hash that is needed is never
    /// also a provenance reference.
    pub fn write(&self, writer: &mut ContainerWriter) {
        let needs: std::collections::BTreeSet<ContentHash> = self.needs.iter().copied().collect();
        let provenance: std::collections::BTreeSet<ContentHash> =
            self.provenance.iter().copied().filter(|h| !needs.contains(h)).collect();
        for h in needs {
            writer.reference(h, ReferenceKind::NeedsBytes);
        }
        for h in provenance {
            writer.reference(h, ReferenceKind::Provenance);
        }
    }
}

/// Writes a JSON value as the one chunk of a container of `kind`, with `names` as its reference
/// list, and publishes it. In a debug build a stored artifact that the JSON names (quoted
/// lower-case hex of 64 digits) and `names` does not is the error `undeclared_reference`: the
/// clean-up follows only the reference list, so every test that writes the value checks it.
pub fn put_json<T: Serialize>(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    kind: &str,
    value: &T,
    names: &Names,
) -> Result<ContentHash, TaskFailure> {
    put_json_packed(store, scope, kind, value, names, Vec::new())
}

/// [`put_json`] with the bytes of small artifacts carried in the container, `packed` (each name
/// with its bytes): one publication for all of them (plans/fv/platform.md §3.4 "Pack files").
/// Each keeps its own name; the store reads it from its range in the container.
pub fn put_json_packed<T: Serialize>(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    kind: &str,
    value: &T,
    names: &Names,
    packed: Vec<(ContentHash, Vec<u8>)>,
) -> Result<ContentHash, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let json = parallaxcraft_types::canonical::to_canonical_json(value).map_err(|e| encode(e.to_string()))?;
    #[cfg(debug_assertions)]
    undeclared(store, kind, &json, names)?;
    let mut writer = ContainerWriter::new(kind, 1).map_err(|e| encode(e.to_string()))?;
    names.write(&mut writer);
    writer.chunk(1, 1, json).map_err(|e| encode(e.to_string()))?;
    if !packed.is_empty() {
        parallaxcraft_artifact::pack::add_items(&mut writer, packed).map_err(|e| encode(e.to_string()))?;
    }
    let (_, bytes) = writer.finish().map_err(|e| encode(e.to_string()))?;
    Ok(store.put(scope, &bytes, NameRule::Container)?.name)
}

/// The hashes that a JSON text names: quoted lower-case hex of 64 digits.
#[cfg(any(debug_assertions, test))]
pub(crate) fn hashes_in_json(json: &[u8]) -> Vec<ContentHash> {
    let mut out = Vec::new();
    for (at, _) in json.iter().enumerate().filter(|(_, b)| **b == b'"') {
        let Some(text) = json.get(at + 1..at + 65) else { break };
        if json.get(at + 65) != Some(&b'"') || !text.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            continue;
        }
        if let Some(hash) = std::str::from_utf8(text).ok().and_then(|t| t.parse::<ContentHash>().ok()) {
            out.push(hash);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The check of [`put_json`] in a debug build: every stored artifact that the JSON names is in
/// `names`.
#[cfg(debug_assertions)]
fn undeclared(store: &dyn ArtifactStore, kind: &str, json: &[u8], names: &Names) -> Result<(), TaskFailure> {
    use parallaxcraft_store::StoreError;
    let declared: std::collections::BTreeSet<&ContentHash> =
        names.needs.iter().chain(&names.provenance).collect();
    for hash in hashes_in_json(json).into_iter().filter(|h| !declared.contains(h)) {
        // A head that reads, or a plain artifact (no container head): stored.
        let stored = match store.head(&hash, &READ_BUDGET) {
            Ok(_) | Err(StoreError::NotAContainer(_) | StoreError::Damaged { .. }) => true,
            Err(_) => false,
        };
        if stored {
            return Err(TaskFailure::Error {
                code: "undeclared_reference".into(),
                detail: format!("a {kind} names the stored artifact {hash} and does not declare it"),
            });
        }
    }
    Ok(())
}

/// Reads a JSON container written by [`put_json`], checked, and checks its kind.
pub fn get_json<T: DeserializeOwned>(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    kind: &str,
) -> Result<T, TaskFailure> {
    let mut read = store.open_container(name, &READ_BUDGET)?;
    if read.head().kind() != kind {
        return Err(TaskFailure::Error {
            code: "wrong_input".into(),
            detail: format!("{name} is a {}, not a {kind}", read.head().kind()),
        });
    }
    let bytes = read.chunk(1, &READ_BUDGET)?;
    serde_json::from_slice(&bytes)
        .map_err(|e| TaskFailure::Error { code: "wrong_input".into(), detail: format!("{name}: {e}") })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference list of a JSON output keeps what it needs and only that (plans/fv/
    /// platform.md §3.4), and a debug build refuses a stored artifact that the JSON names and
    /// does not declare: the clean-up follows the list alone.
    #[test]
    fn json_outputs_declare_what_they_name() {
        let tmp = tempfile::tempdir().unwrap();
        let root = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let store = parallaxcraft_store::LocalFolder::open(root).unwrap();
        let scope = TempScope::new("test", "names").unwrap();
        let needed = store.put(&scope, b"needed", NameRule::Plain).unwrap().name;
        let source = store.put(&scope, b"source", NameRule::Plain).unwrap().name;
        let value = (needed, source);
        let names = Names::needs([needed]).and_provenance([source, needed]);
        let json = put_json(&store, &scope, "t.names", &value, &names).unwrap();
        assert_eq!(store.needs(&json, &READ_BUDGET).unwrap(), vec![needed]);
        if cfg!(debug_assertions) {
            let refused = put_json(&store, &scope, "t.names", &value, &Names::needs([needed]));
            assert!(
                matches!(refused, Err(TaskFailure::Error { code, .. }) if code == "undeclared_reference")
            );
        }
    }
}
