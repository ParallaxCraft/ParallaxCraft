#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The application engine (plans/fv/platform.md §3.3 row `parallaxcraft-engine`): projects,
//! commands, revisions, job planning, and the coordinator; the in-process [`EngineClient`].
//!
//! A workflow request runs in this order (app subplan §2.7, "Pipeline input rules"): parse and
//! validate (a refused file makes no project and no edit); the request record and the lookup
//! of its id (a retry repeats no accepted step and makes at most one job); the setup edits,
//! each with the operation id `<request id>/<step id>`; the job on the revision of the last
//! setup edit; the run.
//!
//! [`harness::StageHarness`] runs one stage alone from pinned input artifacts on the real job
//! system and store (plans/plan.md §8.6 rule 2).

//!
//! The queries of a published dense cloud (the support histogram and the filtered points of
//! C7) are in [`cloud`].

mod browse;
pub mod changed;
mod clean;
pub mod cloud;
mod control;
mod decoded;
pub mod doctor;
pub mod estimate;
pub mod frame;
pub mod gpu;
pub mod harness;
mod orientation_view;
mod planner;
pub mod relink;
mod review;
pub mod rights;
mod sensors;
mod surface_tiles;
mod surface_view;
mod switched_off;
mod tie_colours;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub use control::{ControlledClient, open_write};
use parallaxcraft_client::{EngineClient, JobControl};
use parallaxcraft_commands::{Command, CommandResult, EditReport, Query, QueryResult, StageReport, Status};
use parallaxcraft_coord::{CoordError, Coordinator};
use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_jobs::{FailurePolicy, JobId, JobState, JobStatus, StageOutcome, StageSpec};
use parallaxcraft_pipeline::stages::export_set;
use parallaxcraft_pipeline::workflow::{OnFailure, ProjectMode, SetupStep, Workflow};
use parallaxcraft_project::revision::{Block, PathText, Revision, SourceFolder};
use parallaxcraft_project::{Created, HeadRecord, OpenMode, Project, ProjectError, Stream};
use parallaxcraft_types::{
    CONFIDENCE_MAX_KEY, CONFIDENCE_THRESHOLD_KEY, ConfidenceFilter, ConfidenceThreshold, ContentHash,
    ExcludedImages, MaskImport, SensorEdit, SetupArgs, ThresholdError,
};
pub use parallaxcraft_worker::Admission;
pub use parallaxcraft_worker::RunnerPool;
use parallaxcraft_worker::{RunnerCommand, Worker};

pub use planner::JobRequest;
use planner::StagePlanner;
use rights::JobRights;

/// What the save of the confidence threshold did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedThreshold {
    /// The revision that holds the value: a new one, or the head when nothing changed.
    pub revision: ContentHash,
    /// False when the value was saved already: no revision was made.
    pub changed: bool,
    pub value: ConfidenceThreshold,
    /// The saved upper bound, or none.
    pub max: Option<ConfidenceThreshold>,
}

/// What `products.make_current` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MadeCurrent {
    /// The revision that holds the choice.
    pub revision: ContentHash,
    /// The product kind.
    pub kind: String,
}

/// What a workflow run did: its job and its setup edits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkflowRun {
    pub job: JobId,
    pub edits: Vec<EditReport>,
}

/// An engine failure.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Project(#[from] ProjectError),
    #[error(transparent)]
    Coord(#[from] CoordError),
    #[error("the project is open read-only: {0}")]
    ReadOnly(String),
    #[error("{0}")]
    Refused(String),
    /// An edit that names a revision which the head has moved past, with a change of the
    /// same setting in between (plans/plan.md §3.4 "Edits name their revision").
    #[error("conflict: {0}")]
    Conflict(String),
}

/// Where tasks run.
#[derive(Clone, Debug)]
pub enum Execution {
    /// Runner processes (the production path), with the client's `gpu` setting (the CLI's
    /// `--gpu`, the GUI's choice), which holds over a workflow file's; `None`: the file's, else
    /// `auto`.
    /// `runners` keeps the worker and its runner processes between the jobs of the client
    /// (plans/fv/platform.md §3.6 "Warm runners"); clones of the execution share it.
    Processes { command: RunnerCommand, slots: usize, gpu: Option<GpuSetting>, runners: RunnerPool },
    /// Threads of this process (tests only).
    Threads { slots: usize },
}

/// An open project with its coordinator.
#[derive(Debug)]
pub struct Engine {
    coord: Coordinator,
    node: String,
    execution: Execution,
    /// The budget of the node and its workstation record; `None`: the defaults of the
    /// execution (runner processes: the workstation record of the user's app data; threads:
    /// the reservations of this process only).
    admission: Option<Admission>,
    /// The rights of the client whose command this engine runs; a job that it makes keeps
    /// them. `None`: the rights of the user who runs the app.
    rights: Option<JobRights>,
    /// What the GPU offered the last job this engine ran (for its report).
    gpu_offer: Option<Arc<gpu::GpuOffer>>,
    /// The resolved settings of the last job this engine ran (for its report, pxc-kq0w).
    resolved: Option<Resolved>,
    /// Tests only: the `gpu` setting of tasks in threads ([`Engine::set_gpu_in_threads`]).
    threads_gpu: Option<GpuSetting>,
    /// Tests only: the GPU offer of its runs instead of this node's ([`Engine::set_gpu_offer`]).
    given_offer: Option<Arc<gpu::GpuOffer>>,
    /// Where its worker reads the machine's memory now (tests: a given machine).
    machine: parallaxcraft_worker::MachineWatch,
    /// The scratch cache of its worker (decoded photos, views, the surface index); `None`: none.
    scratch: Option<parallaxcraft_worker::Scratch>,
    /// A stated disk budget of the project store ([`Engine::set_store_budget`]).
    store_budget: Option<u64>,
    /// A dry engine ([`Engine::open_dry`]): a job is planned, not run, and its estimate goes
    /// here.
    dry: Option<DrySlot>,
    /// The job whose request a dry run plans again (`job.again`): its steps are compared.
    again: Option<JobId>,
    /// The time left and share done of the job that runs, for its progress snapshots (set when
    /// the run starts).
    pub(crate) meter: Arc<std::sync::Mutex<Option<estimate::RunClock>>>,
    /// The meter's estimate at the start of the last run of this engine ([`Engine::first_estimate`]).
    first_estimate: Option<parallaxcraft_commands::estimate::RunTime>,
    /// A watcher of the jobs this engine runs ([`Engine::set_watch`]), beside the meter.
    watch: Watch,
}

/// A watcher of job progress: the state after each durable batch, and at least once a second
/// while a long task runs.
pub type Watcher = Box<dyn FnMut(&JobState) + Send>;

#[derive(Clone, Default)]
struct Watch(Arc<std::sync::Mutex<Option<Watcher>>>);

impl std::fmt::Debug for Watch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Watch")
    }
}

/// Where a dry engine puts the estimate of the job it planned.
pub type DrySlot = Arc<std::sync::Mutex<Option<parallaxcraft_commands::estimate::EstimateReport>>>;

/// The scratch cache of an execution: `PARALLAXCRAFT_SCRATCH` and its size settings
/// ([`parallaxcraft_worker::scratch_setting`]); unset, the platform cache folder for runner
/// processes, and none for tasks in threads (tests).
fn default_scratch(execution: &Execution) -> Option<parallaxcraft_worker::Scratch> {
    let folder = match execution {
        Execution::Processes { .. } => {
            craft_settings::paths::cache_dir("parallaxcraft").map(|d| d.join("scratch"))
        }
        Execution::Threads { .. } => None,
    };
    parallaxcraft_worker::scratch_setting(folder)
}

/// The environment variable that keeps the estimation layers of a run (`1`): the pass A and pass B
/// depth maps stay as a cache instead of going when their readers end
/// ([`Coordinator::set_keep_layers`]), for the tools that replay the depth filter on the maps of
/// a kept project. The GUI gives the same as its setting ([`set_keep_intermediate`]).
pub const KEEP_LAYERS_VARIABLE: &str = "PARALLAXCRAFT_KEEP_LAYERS";

/// "Keep intermediate data" of the GUI's Preferences (app subplan §6.5, "Storage and cache"):
/// the estimation layers stay as a cache, as [`KEEP_LAYERS_VARIABLE`] keeps them, for the next
/// engine opened in this process. Off by default: they go when their readers end.
static KEEP_INTERMEDIATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Gives this process the "keep intermediate data" setting.
pub fn set_keep_intermediate(keep: bool) {
    KEEP_INTERMEDIATE.store(keep, std::sync::atomic::Ordering::Relaxed);
}

fn request_table(request_id: &str, command: &str, hash: &str) -> toml::Table {
    let mut t = toml::Table::new();
    t.insert("request_id".into(), request_id.into());
    t.insert("command".into(), command.into());
    t.insert("hash".into(), hash.into());
    t
}

impl Engine {
    fn with(project: Project, node: &str, execution: Execution) -> Result<Self, EngineError> {
        // What a later job's time left takes of an earlier one stays known while that one rests.
        let mut coord = Coordinator::load(Arc::new(project), |state| {
            estimate::forecast::RunMeter::sizes_of(state).to_vec()
        })?;
        coord.set_request_roots(Box::new(clean::request_pins));
        let keep = KEEP_INTERMEDIATE.load(std::sync::atomic::Ordering::Relaxed);
        coord.set_keep_layers(keep || std::env::var(KEEP_LAYERS_VARIABLE).is_ok_and(|v| v.trim() == "1"));
        // A run measures its own time, whether a front end watches it ([`control`]) or not.
        let meter: Arc<std::sync::Mutex<Option<estimate::RunClock>>> = Arc::default();
        let watched = Arc::clone(&meter);
        let watch = Watch::default();
        let watcher = watch.clone();
        coord.set_observer(Some(Box::new(move |state, _, _| {
            if let Some(m) = watched.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
                m.observe(state);
            }
            if let Some(w) = watcher.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
                w(state);
            }
        })));
        let scratch = default_scratch(&execution);
        Ok(Self {
            coord,
            node: node.into(),
            execution,
            admission: None,
            rights: None,
            gpu_offer: None,
            resolved: None,
            threads_gpu: None,
            given_offer: None,
            machine: parallaxcraft_worker::MachineWatch::default(),
            scratch,
            store_budget: None,
            dry: None,
            again: None,
            meter,
            first_estimate: None,
            watch,
        })
    }

    /// Opens a project dry for an estimate (plans/fv/jobs.md §4.12 "Preflight"): the commands
    /// of this engine run with the code of a run on [`Project::open_dry`], so their edits and
    /// records stay in memory; a job is planned by [`Coordinator::plan_only`] and not run, and
    /// its estimate goes to `slot`. Nothing reaches the project folder or its store.
    pub fn open_dry(
        path: &Path,
        node: &str,
        execution: Execution,
        slot: DrySlot,
    ) -> Result<Self, EngineError> {
        let mut engine = Self::with(Project::open_dry(path, node)?, node, execution)?;
        engine.dry = Some(slot);
        Ok(engine)
    }

    /// Makes this engine dry: its jobs are planned, not run (a project made for an estimate in
    /// a folder of its own).
    pub(crate) fn make_dry(&mut self, slot: DrySlot) {
        self.dry = Some(slot);
    }

    /// The folder of the workstation record, where the speed history is: the budget's record,
    /// else the user's app data for runner processes; none for tasks in threads with no record.
    fn workstation_folder(&self) -> Option<PathBuf> {
        let record = match (&self.admission, &self.execution) {
            (Some(a), _) => a.record.clone(),
            (None, Execution::Processes { slots, .. }) => Admission::workstation(*slots).record,
            (None, Execution::Threads { .. }) => None,
        };
        record.and_then(|r| r.parent().map(Path::to_path_buf))
    }

    /// Sets the rights of the client: a job that this engine makes keeps them.
    pub fn keeping(mut self, rights: Option<&JobRights>) -> Self {
        self.rights = rights.cloned();
        self
    }

    /// Sets the budget of the node and its workstation record (plans/fv/jobs.md §4.7).
    pub fn set_admission(&mut self, admission: Admission) {
        self.admission = Some(admission);
    }

    /// Tests only: its worker reads the machine's memory from `machine` (a given machine whose
    /// available memory changes as another program's use).
    pub fn set_machine(&mut self, machine: parallaxcraft_worker::MachineWatch) {
        self.machine = machine;
    }

    /// Tests only (tier 1 on a real GPU): tasks in threads use the GPU of `setting`. Without it
    /// tasks in threads never do, so no test of the gate opens a device.
    pub fn set_gpu_in_threads(&mut self, setting: Option<GpuSetting>) {
        self.threads_gpu = setting;
    }

    /// Tests only: a run whose setting allows a GPU plans with `offer` instead of probing this
    /// node's GPU (a GPU slot whose device the runners cannot open, with no device opened here).
    pub fn set_gpu_offer(&mut self, offer: Option<gpu::GpuOffer>) {
        self.given_offer = offer.map(Arc::new);
    }

    /// The time of the last job that this engine ran, as its meter estimated it at the first look
    /// at the job: the preflight of the same request gives the same (plans/fv/jobs.md §4.7).
    pub fn first_estimate(&self) -> Option<&parallaxcraft_commands::estimate::RunTime> {
        self.first_estimate.as_ref()
    }

    /// Shows the state of each job it runs to `watcher` as the job goes (`None`: none), as a
    /// progress line of a long measure run (pxc-etub). It changes no result.
    pub fn set_watch(&mut self, watcher: Option<Watcher>) {
        *self.watch.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = watcher;
    }

    /// The admission of a run in `project`: the one set on the engine, else the defaults (with
    /// the workstation record for runner processes) and the scratch budget of the disk of the
    /// scratch folder, or of the project without one.
    fn admission_for(&self, project: &Path) -> Admission {
        if let Some(a) = &self.admission {
            return a.clone();
        }
        let base = match &self.execution {
            Execution::Processes { slots, .. } => Admission::workstation(*slots),
            Execution::Threads { slots } => Admission::defaults(*slots),
        };
        let folder = self.scratch.as_ref().map_or_else(|| project.to_path_buf(), |s| PathBuf::from(&s.path));
        base.with_scratch_disk(&folder, self.scratch.as_ref().and_then(|s| s.reserve))
    }

    /// Sets the scratch cache of its worker (`None`: none). It changes no result.
    pub fn set_scratch(&mut self, scratch: Option<parallaxcraft_worker::Scratch>) {
        self.scratch = scratch;
    }

    /// Sets a stated disk budget of the project store (`None`: the free space of its file
    /// system alone): the storage checks of the preflight and before a planned stage's grants
    /// see at most this much free (plans/fv/jobs.md §4.12; a node's disk budget, and tests).
    pub fn set_store_budget(&mut self, bytes: Option<u64>) {
        self.store_budget = bytes;
    }

    /// The free space of the project store that the storage checks see: its file system's,
    /// within the stated budget.
    fn store_free(budget: Option<u64>, root: &Path) -> Option<u64> {
        match (parallaxcraft_worker::admission::free_space(root), budget) {
            (Some(free), Some(b)) => Some(free.min(b)),
            (free, b) => free.or(b),
        }
    }

    /// Opens a project. In a second process the project opens read-only.
    pub fn open(path: &Path, mode: OpenMode, node: &str, execution: Execution) -> Result<Self, EngineError> {
        Self::with(Project::open(path, mode, node)?, node, execution)
    }

    /// Makes a project for a request (a retry of the same request finds it).
    pub fn create(
        path: &Path,
        request: &toml::Table,
        node: &str,
        execution: Execution,
    ) -> Result<(Self, Created), EngineError> {
        // One path rule (D20): the head file `<name>.pxc` or the data folder `<name>.files`.
        let paths = parallaxcraft_project::layout::ProjectPaths::of(path).map_err(EngineError::Refused)?;
        let (project, created) = Project::create(&paths.parent, &paths.name, node, request)?;
        Ok((Self::with(project, node, execution)?, created))
    }

    pub fn project(&self) -> &Arc<Project> {
        self.coord.project()
    }

    pub fn coordinator(&self) -> &Coordinator {
        &self.coord
    }

    fn writable(&self) -> Result<(), EngineError> {
        match self.project().read_only() {
            Some(reason) => Err(EngineError::ReadOnly(format!("{reason:?}"))),
            None => Ok(()),
        }
    }

    /// The request record of `request_id`, if one is accepted: its `command` and `hash`.
    fn request_record(&self, request_id: &str) -> Result<Option<(String, String)>, EngineError> {
        // The requests alone: a whole replay of a large project took a minute (pxc-44s2).
        let replay = self.project().replay_of(&[Stream::Requests])?;
        let text = |item: &toml::Table, key: &str| {
            item.get(key).and_then(toml::Value::as_str).unwrap_or_default().to_string()
        };
        Ok(replay
            .entries
            .iter()
            .filter(|e| e.stream == Stream::Requests)
            .find(|e| e.item.get("request_id").and_then(toml::Value::as_str) == Some(request_id))
            .map(|e| (text(&e.item, "command"), text(&e.item, "hash"))))
    }

    /// Accepts a request record once; the same id with another command or content is refused.
    pub fn accept_request(&self, request_id: &str, command: &str, hash: &str) -> Result<(), EngineError> {
        self.writable()?;
        match self.request_record(request_id)? {
            Some((c, h)) if c == command && h == hash => Ok(()),
            Some(_) => {
                Err(EngineError::Refused(format!("the request id {request_id} names another request")))
            }
            None => {
                self.project().append(&Stream::Requests, &[request_table(request_id, command, hash)])?;
                Ok(())
            }
        }
    }

    /// The revision of the head that an operation id made, if there is one.
    fn head_of_op(replay: &parallaxcraft_project::Replay, op: &str) -> Option<Option<ContentHash>> {
        replay
            .entries
            .iter()
            .filter(|e| e.stream == Stream::Heads)
            .find(|e| {
                e.item.get("decision").and_then(|d| d.get("op")).and_then(toml::Value::as_str) == Some(op)
            })
            .map(|e| {
                let head: Option<HeadRecord> = toml::Value::Table(e.item.clone()).try_into().ok();
                head.and_then(|h| h.revision)
            })
    }

    /// A setup edit with its operation id: a new revision and its head record. An edit whose
    /// operation id has a head already is not applied again. Gives the revision that holds the
    /// edit.
    pub fn setup_edit(
        &mut self,
        op: &str,
        edit: impl FnOnce(&mut Block),
    ) -> Result<ContentHash, EngineError> {
        self.setup_edit_revision(op, |revision| {
            let block = revision
                .block_mut(1)
                .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
            edit(block);
            Ok(())
        })
    }

    /// [`Self::setup_edit`] of the whole revision (its source roots too).
    pub fn setup_edit_revision(
        &mut self,
        op: &str,
        edit: impl FnOnce(&mut Revision) -> Result<(), EngineError>,
    ) -> Result<ContentHash, EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            return Ok(made.unwrap_or(head_hash));
        }
        let mut revision = head.child(head_hash, op);
        edit(&mut revision)?;
        let hash = self.project().write_revision(&revision)?;
        let mut decision = toml::Table::new();
        decision.insert("op".into(), op.into());
        self.project().append(&Stream::Heads, &[HeadRecord { revision: Some(hash), decision }])?;
        Ok(hash)
    }

    /// Saves the confidence threshold (C7; plans/fv/dense.md §5.11): one value per project, a
    /// setup edit and not a job step, with the optional upper bound: the filter is saved as a
    /// whole, so a filter with no maximum clears a saved one. `expected` is the revision the caller saw. A head that has
    /// moved is fine when the effective value has not changed since that revision; else the edit
    /// is a [`EngineError::Conflict`] and nothing is written. A value that is saved already makes
    /// no revision (`changed` is false), so nothing is out of date because of it; the products
    /// that use the value declare it as an input and never read the revision.
    pub fn save_confidence_threshold(
        &mut self,
        filter: impl Into<ConfidenceFilter>,
        expected: Option<&ContentHash>,
        op: &str,
    ) -> Result<SavedThreshold, EngineError> {
        let filter = filter.into();
        let (value, max) = (filter.min, filter.max);
        ConfidenceFilter::new(value, max).map_err(|e| EngineError::Refused(e.to_string()))?;
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        let text = value.to_string();
        // A retry of the same operation gives the revision that it made.
        if let Some(made) = Self::head_of_op(&replay, op) {
            return Ok(SavedThreshold { revision: made.unwrap_or(head_hash), changed: true, value, max });
        }
        let refuse = |e: ThresholdError| EngineError::Refused(format!("the saved threshold is damaged: {e}"));
        let at_head = head.effective_confidence_filter().map_err(refuse)?;
        if let Some(expected) = expected.filter(|e| **e != head_hash) {
            let mut at = head.parent;
            let seen = loop {
                let Some(hash) = at else {
                    return Err(EngineError::Refused(format!(
                        "revision {expected} is not in the history of this project"
                    )));
                };
                let revision = self.project().read_revision(&hash)?;
                if hash == *expected {
                    break revision;
                }
                at = revision.parent;
            };
            let before = seen.effective_confidence_filter().map_err(refuse)?;
            if before != at_head {
                return Err(EngineError::Conflict(format!(
                    "the confidence threshold was {before} in revision {expected} and is {at_head} now"
                )));
            }
        }
        if head.block(Revision::SETTINGS_BLOCK).is_some_and(|b| {
            b.saved_confidence_threshold().ok().flatten() == Some(value)
                && b.saved_confidence_max().ok() == Some(max)
        }) {
            return Ok(SavedThreshold { revision: head_hash, changed: false, value, max });
        }
        let revision = self.setup_edit(op, |block| {
            block.settings.insert(CONFIDENCE_THRESHOLD_KEY.into(), toml::Value::String(text));
            match max {
                Some(m) => {
                    block.settings.insert(CONFIDENCE_MAX_KEY.into(), toml::Value::String(m.to_string()))
                }
                None => block.settings.remove(CONFIDENCE_MAX_KEY),
            };
        })?;
        Ok(SavedThreshold { revision, changed: true, value, max })
    }

    /// Makes a product current for its kind (`products.make_current`; app subplan §3.5, plans/plan.md
    /// §3.4 "Publication"): an edit, never a view action. `header` names the product; `component`,
    /// when given, is the component the caller works on, and a product of another one is refused.
    /// An out-of-date product is refused. `expected` is the revision the caller saw: a head that
    /// has moved is fine when the products of the kind are as they were there; else the edit is
    /// a [`EngineError::Conflict`] and nothing is written. The choice is recorded in the block, so
    /// a job requested before it publishes its product of the kind as not current. A retry of
    /// the same `op` gives the revision that it made.
    ///
    /// The full and the decimated surface are one choice of "the current surface" (app subplan
    /// §3.5): a step that takes the current surface reads the decimated one when one is current,
    /// so making a full surface current also makes no decimated surface current (and records the
    /// choice for both kinds); making a decimated surface current keeps its full surface current,
    /// which a decimation reads.
    pub fn make_current(
        &mut self,
        header: &ContentHash,
        component: Option<u32>,
        expected: &ContentHash,
        op: &str,
    ) -> Result<MadeCurrent, EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        let block = head.block(1).ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
        // A product listed in several records (a step run again with the same result) is its
        // newest record.
        let entry = block.products.iter().rev().find(|p| p.header == *header).cloned().ok_or_else(|| {
            EngineError::Refused(format!("product: {header} is not a product of this project"))
        })?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            return Ok(MadeCurrent { revision: made.unwrap_or(head_hash), kind: entry.kind });
        }
        if let Some(why) = &entry.out_of_date {
            return Err(EngineError::Refused(format!(
                "the product is out of date ({why}): a later step would read stale data; run its step again"
            )));
        }
        if let Some(wanted) = component {
            match browse::product_component(self.project().store(), header) {
                Some(c) if c == wanted => {}
                Some(c) => {
                    return Err(EngineError::Refused(format!(
                        "the product belongs to component {c}, not to component {wanted}"
                    )));
                }
                None => {
                    return Err(EngineError::Refused(format!(
                        "the product names no component, so it cannot be the product of component {wanted}"
                    )));
                }
            }
        }
        let full = parallaxcraft_pipeline::info::C08.output;
        let family: Vec<String> = if entry.kind == full {
            vec![full.to_string(), parallaxcraft_pipeline::info::C09.output.to_string()]
        } else {
            vec![entry.kind.clone()]
        };
        // What the caller saw of the kinds: the products, which is current, which out of date.
        let of_kind = |b: Option<&parallaxcraft_project::revision::Block>| -> Vec<(u64, bool, bool)> {
            b.map(|b| {
                b.products
                    .iter()
                    .filter(|p| family.contains(&p.kind))
                    .map(|p| (p.id, p.current, p.out_of_date.is_some()))
                    .collect()
            })
            .unwrap_or_default()
        };
        if *expected != head_hash {
            let mut at = head.parent;
            let seen = loop {
                let Some(hash) = at else {
                    return Err(EngineError::Refused(format!(
                        "revision {expected} is not in the history of this project"
                    )));
                };
                let revision = self.project().read_revision(&hash)?;
                if hash == *expected {
                    break revision;
                }
                at = revision.parent;
            };
            if of_kind(seen.block(1)) != of_kind(Some(block)) {
                return Err(EngineError::Conflict(format!(
                    "the products of kind {} changed after revision {expected}: look again and choose",
                    entry.kind
                )));
            }
        }
        let id = entry.id;
        let revision = self.setup_edit(op, |block| {
            for p in block.products.iter_mut().filter(|p| family.contains(&p.kind)) {
                p.current = p.id == id;
            }
            for kind in &family {
                block.chosen.insert(
                    kind.clone(),
                    parallaxcraft_project::revision::ChosenProduct { product: id, op: op.to_string() },
                );
            }
        })?;
        Ok(MadeCurrent { revision, kind: entry.kind })
    }

    /// Excludes images of the block by label, or includes them again (a setup edit; MVP-C1
    /// settings). The images stay in the inventory with their features; the stages that choose
    /// the images to use leave the excluded ones out. A label need not be in the inventory yet
    /// (a pipeline file can exclude an image before the ingest that reads it). An edit that
    /// changes nothing makes no revision. Gives the revision that holds the set, whether it
    /// changed, and the number of excluded labels after the edit.
    pub fn exclude_images(
        &mut self,
        labels: &[String],
        exclude: bool,
        op: &str,
    ) -> Result<(ContentHash, bool, usize), EngineError> {
        self.writable()?;
        let labels = ExcludedImages::new(labels.iter().cloned()).map_err(EngineError::Refused)?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        let block = head
            .block(Revision::SETTINGS_BLOCK)
            .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
        let mut set = block
            .excluded_images()
            .map_err(|e| EngineError::Refused(format!("the saved excluded images are damaged: {e}")))?;
        let changed = if exclude { set.exclude(labels.labels()) } else { set.include(labels.labels()) };
        // A retry of the same operation gives the revision that it made.
        if let Some(made) = Self::head_of_op(&replay, op) {
            return Ok((made.unwrap_or(head_hash), true, set.len()));
        }
        if !changed {
            return Ok((head_hash, false, set.len()));
        }
        let count = set.len();
        let revision = self.setup_edit(op, |block| block.set_excluded_images(&set))?;
        Ok((revision, true, count))
    }

    /// The image inventory of the head revision, if the block has one.
    fn head_inventory(
        &self,
    ) -> Result<Option<parallaxcraft_pipeline::stages::c01_ingest::Inventory>, EngineError> {
        let (_, head) = self.project().current_head()?;
        let Some(product) =
            head.block(1).and_then(|b| b.current_product(parallaxcraft_pipeline::info::C01.output, "block"))
        else {
            return Ok(None);
        };
        parallaxcraft_pipeline::stages::c01_ingest::read_inventory(self.project().store(), &product.header)
            .map(Some)
            .map_err(|e| EngineError::Refused(format!("the image inventory cannot be read: {e}")))
    }

    /// Runs the exclusion edit of `images.exclude` or `images.include` and gives its result: the
    /// edit, the counts, and a warning for each label that the inventory does not have.
    fn exclusion_result(
        &mut self,
        command: &str,
        request_id: String,
        labels: &[String],
        exclude: bool,
        inventory: Option<parallaxcraft_pipeline::stages::c01_ingest::Inventory>,
    ) -> Result<CommandResult, EngineError> {
        let (revision, changed, count) =
            self.exclude_images(labels, exclude, &format!("{request_id}/edit"))?;
        let mut r = CommandResult::new(command, Status::Ok);
        r.request_id = Some(request_id);
        r.artifacts.push(revision.to_hex());
        r.counts.insert("named".into(), labels.len() as u64);
        r.counts.insert("excluded".into(), count as u64);
        if let Some(inventory) = &inventory {
            let known: std::collections::BTreeSet<&str> =
                inventory.images.iter().map(|i| i.label.as_str()).collect();
            for l in labels.iter().filter(|l| !known.contains(l.as_str())) {
                r.warnings.push(format!("{l:?} is not an image of the inventory"));
            }
        }
        r.edits.push(EditReport {
            step: command.into(),
            kind: if exclude { "exclude_images" } else { "include_images" }.into(),
            revision: revision.to_hex(),
            changed,
            value: Some(count.to_string()),
            max: None,
        });
        Ok(r)
    }

    /// Adds a source folder to the block (a setup edit): the whole folder, or only `files`
    /// (relative paths; see [`parallaxcraft_pipeline::workflow::file_list`]). Files added to a
    /// folder that the block has join its list; a whole folder replaces a list. Gives the
    /// revision that holds the edit.
    pub fn add_images(
        &mut self,
        folder: &Path,
        files: &[String],
        op: &str,
    ) -> Result<ContentHash, EngineError> {
        if !folder.is_absolute() || !folder.is_dir() {
            return Err(EngineError::Refused(format!("{} is not a folder", folder.display())));
        }
        let files =
            parallaxcraft_pipeline::workflow::file_list(files.to_vec()).map_err(EngineError::Refused)?;
        // The folder's root: the stored identity of the directory opened now (D14.11).
        let identity = parallaxcraft_store::source::identity_of_folder(folder)
            .map_err(|e| EngineError::Refused(format!("{}: {e}", folder.display())))?;
        let path = PathText::from_os(folder.as_os_str());
        self.setup_edit_revision(op, |revision| {
            // A folder of the block at this path keeps its root when it is the same directory.
            let known_root = revision.blocks.iter().find(|b| b.id == 1).and_then(|b| {
                b.sources
                    .iter()
                    .map(|s| s.root)
                    .find(|id| revision.root(*id).is_some_and(|r| r.path == path && r.identity == identity))
            });
            let root = match known_root {
                Some(id) => id,
                None => revision.root_for(path, identity),
            };
            let block = revision
                .block_mut(1)
                .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
            match block.sources.iter_mut().find(|s| s.root == root) {
                None => block
                    .sources
                    .push(SourceFolder { root, files: files.into_iter().map(PathText::Utf8).collect() }),
                Some(known) if files.is_empty() => known.files.clear(),
                Some(known) if !known.files.is_empty() => {
                    known.files.extend(files.into_iter().map(PathText::Utf8));
                    known.files.sort();
                    known.files.dedup();
                }
                Some(_) => {}
            }
            Ok(())
        })
    }

    /// Starts a job for a request on the current head (the revision of the last setup edit).
    /// The same request id gives the job it made.
    pub fn start_job(&mut self, request: &JobRequest, policy: FailurePolicy) -> Result<JobId, EngineError> {
        self.writable()?;
        if let Some(job) = self.coord.job_of_request(&request.request_id) {
            return Ok(job.job);
        }
        let stages = request
            .steps
            .iter()
            .map(|s| StageSpec {
                id: s.id.clone(),
                kind: s.stage.clone(),
                after: s.inputs.values().cloned().collect(),
            })
            .collect();
        let text = rights::request_text(request, self.rights.as_ref()).map_err(EngineError::Refused)?;
        let (revision, _) = self.project().current_head()?;
        Ok(self.coord.create_job(text.as_bytes(), &request.request_id, revision, stages, policy)?)
    }

    /// Runs a job until it ends or pauses.
    pub fn run_job(&mut self, job: JobId, cancel: &AtomicBool) -> Result<(), EngineError> {
        self.run_job_with(job, cancel, None)
    }

    /// The run's `gpu` setting: the client's, else the workflow file's, else `auto`. Tasks in
    /// threads (tests) have `off` unless [`Engine::set_gpu_in_threads`] says otherwise.
    pub fn gpu_setting(&self, file: Option<&GpuSetting>) -> GpuSetting {
        match &self.execution {
            Execution::Processes { gpu, .. } => gpu.clone().or_else(|| file.cloned()).unwrap_or_default(),
            Execution::Threads { .. } => self.threads_gpu.clone().unwrap_or(GpuSetting::Off),
        }
    }

    /// Runs a job until it ends or pauses, with the GPU choice of a workflow file.
    fn run_job_with(
        &mut self,
        job: JobId,
        cancel: &AtomicBool,
        file_gpu: Option<&GpuSetting>,
    ) -> Result<(), EngineError> {
        let _job = tracing::info_span!("job", job = job.0).entered();
        self.writable()?;
        let (request, kept) = rights::parse_request(&String::from_utf8_lossy(&self.coord.request(job)?))
            .map_err(|e| EngineError::Refused(format!("the request of job {job}: {e}")))?;
        let state = self.coord.job(job)?;
        let revision = self.project().read_revision(&state.revision)?;
        let project = self.project().clone();
        let store_path = project.path().display().to_string();
        // The GPU of the run (plans/speed.md §S3): a named device must be here; the device is
        // opened and self-tested only for a job with a GPU kernel (tasks in threads, the tests,
        // have the setting `off` unless a tier-1 test sets one).
        let mut setting = self.gpu_setting(file_gpu);
        let mut missing = Vec::new();
        // The node's memory, CPU slots and CPU-in-GPU-steps settings: a typo is refused, never
        // taken for the default.
        let cpu_in_gpu_steps = {
            use parallaxcraft_worker::admission::{memory_setting, slots_setting};
            memory_setting().map_err(EngineError::Refused)?;
            slots_setting().map_err(EngineError::Refused)?;
            parallaxcraft_gpu::setting::cpu_in_gpu_steps().map_err(EngineError::Refused)?
        };
        if setting.names_devices()
            && let Err(e) = parallaxcraft_gpu::device::chosen_all(&setting)
        {
            // A dry run plans on: the estimate lists what is missing.
            if self.dry.is_none() {
                return Err(EngineError::Refused(e.to_string()));
            }
            missing.push(e.to_string());
            setting = GpuSetting::Off;
        }
        let offer = (setting.allows_gpu() && gpu::job_has_gpu_kernels(state))
            .then(|| self.given_offer.clone().unwrap_or_else(|| gpu::offer(&setting)));
        let gpu_memory =
            offer.as_ref().and_then(|o| o.device.as_ref().map(|d| (o.memory, d.kind == "integrated")));
        let gpu_slots: Vec<parallaxcraft_worker::GpuSlot> =
            offer.as_ref().map(|o| o.slots.iter().map(gpu::GpuSlotOffer::slot).collect()).unwrap_or_default();
        // An integrated GPU shares the system memory: its budget is counted once (plans/fv/jobs.md
        // §4.7). Each GPU of the run is one slot with its own budget (§4.7 "GPU slots").
        let with_gpu = |a: Admission| match gpu_memory {
            Some((memory, true)) => Admission { gpus: gpu_slots.clone(), ..a.with_unified_gpu(memory) },
            Some(_) => a.with_gpus(gpu_slots.clone()),
            None => a,
        };
        // The full budget of the node, which the stages split their work by (plans/fv/jobs.md
        // §4.3 "Memory bound"); on unified memory as the stages plan a task by it. With several
        // GPUs, one GPU's side, the smallest (the offer's memory): a task is planned to fit each.
        let node_budget = {
            let full = with_gpu(self.admission_for(project.path())).budget.planned();
            match gpu_memory {
                Some((memory, false)) if gpu_slots.len() > 1 => parallaxcraft_types::Resources {
                    gpu_devices: 0,
                    gpu_device_memory: 0,
                    ..full.with_gpu(parallaxcraft_types::Resources::GPU_PLACES, memory)
                },
                _ => full,
            }
        };
        let history = self.workstation_folder().map(|f| estimate::SpeedHistory::load(&f)).unwrap_or_default();
        let device = offer.as_ref().and_then(|o| o.device.as_ref()).map(|d| d.line());
        let slots = match &self.execution {
            Execution::Processes { slots, .. } | Execution::Threads { slots } => *slots,
        };
        // The setup of the meter of the time left: one for the preflight and the run, so the
        // time before the start is the run's first estimate (plans/fv/jobs.md §4.7).
        let meter_full = {
            let threads =
                std::thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1));
            Some(with_gpu(self.admission_for(project.path())).budget)
                .filter(|b| b.cpu < u32::MAX)
                .unwrap_or(parallaxcraft_types::Resources::cpu(threads, 0, 0))
        };
        let meter_setup = |coord: &Coordinator, sources: &[parallaxcraft_pipeline::stage::SourceRoot]| {
            let state = coord.job(job).ok();
            estimate::forecast::Setup {
                history: history.clone(),
                device: device.clone(),
                full: meter_full,
                slots,
                settings: estimate::sizes::Settings::of(&request.steps),
                earlier: coord
                    .jobs()
                    .filter(|j| j.job != job)
                    .filter_map(|j| Some((j.job, coord.sizes(j.job)?.try_into().ok()?)))
                    .collect(),
                before: state.map_or([None; estimate::sizes::FACTS], |s| estimate::sizes_before(s, sources)),
                now: estimate::history::unix_now(),
            }
        };
        if let Some(slot) = self.dry.clone() {
            let planner = StagePlanner {
                store: project.store(),
                node: &self.node,
                request: &request,
                revision: &revision,
                gpu: offer.as_deref(),
                budget: node_budget,
                history: &history,
            };
            self.coord.plan_only(job, &planner)?;
            let admission = self.admission_for(project.path());
            let (slots, kept_runners) = match &self.execution {
                Execution::Processes { slots, runners, .. } => (*slots, runners.runner_ids().len()),
                Execution::Threads { slots } => (*slots, 0),
            };
            let state = self.coord.job(job)?;
            let full = with_gpu(admission).budget;
            let context = estimate::Context {
                state,
                steps: &request.steps,
                earlier: self.again.and_then(|j| self.coord.head(j)).map(std::borrow::Cow::into_owned),
                earlier_steps: estimate::earlier_steps(
                    &self.coord,
                    state,
                    &history,
                    device.as_deref(),
                    &full,
                )?,
                full,
                slots,
                kept_runners,
                history: history.clone(),
                offer: offer.as_deref(),
                device: device.clone(),
                project: project.path().to_path_buf(),
                scratch: self.scratch.as_ref().map(|s| PathBuf::from(&s.path)),
                store_free: Self::store_free(self.store_budget, project.path()),
                missing,
                declared: state
                    .stages
                    .iter()
                    .filter_map(|s| {
                        use parallaxcraft_coord::Planner as _;
                        Some((s.spec.id.clone(), planner.storage(state, &s.spec)?))
                    })
                    .collect(),
            };
            let mut report = estimate::build(&context);
            let mut meter =
                estimate::forecast::RunMeter::new(meter_setup(&self.coord, &planner.source_roots()));
            meter.observe(0, state);
            report.time = Some(meter.read(0, state));
            if history.classes.is_empty() {
                report.warnings.push(
                    "no speed is measured on this workstation yet: the time is from the speeds this \
                     build ships with, a wide range"
                        .into(),
                );
            }
            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(report);
            return Ok(());
        }
        let worker = match &self.execution {
            Execution::Processes { command, slots, runners, .. } => {
                runners.take(&self.node, &store_path, *slots, command)
            }
            Execution::Threads { slots } => Worker::threads(&self.node, &store_path, *slots),
        }
        .with_admission(with_gpu(self.admission_for(project.path())))
        .with_machine(self.machine.clone());
        let run_settings = run_settings(&setting, offer.as_deref(), &node_budget, slots, &self.execution);
        let worker = worker.with_gpu(setting);
        let worker = worker.with_scratch(self.scratch.clone());
        // A job that keeps a client's rights reads its sources only through its read roots, and
        // its export tasks write only through its write roots (a kept worker forgets the roots of
        // the job before).
        let (read, write) = match kept {
            Some(rights) => (rights.read, Some(rights.write)),
            None => (Vec::new(), None),
        };
        let worker = worker.with_confinement(read, write);
        let planner = StagePlanner {
            store: project.store(),
            node: &self.node,
            request: &request,
            revision: &revision,
            gpu: offer.as_deref(),
            budget: node_budget,
            history: &history,
        };
        self.coord.set_gpu_device(device.clone());
        // The storage check before the grants of a planned stage reads the free space of the
        // project's file system (plans/fv/jobs.md §4.12).
        let root = project.path().to_path_buf();
        let budget = self.store_budget;
        self.coord.set_free_space(Some(Box::new(move || Self::store_free(budget, &root))));
        {
            // The speed rule: a CPU variant in place of a busy GPU when the measured speeds say
            // it ends first (no deterministic mode exists yet that would keep it off, D24).
            self.coord.set_speed_rule(Some(estimate::speed_rule(history.clone(), device.clone())));
            self.coord.set_cpu_in_gpu_steps(cpu_in_gpu_steps);
            *self.meter.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(estimate::RunClock::start(meter_setup(&self.coord, &planner.source_roots())));
        }
        // The measured speeds and sizes of the job join the history of the workstation: at each
        // stage end, pause and memory end of the run (a run cut by a time limit keeps what it
        // measured), and at its end; a later write of the run replaces the earlier one.
        let run = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX).max(1));
        let folder = self.workstation_folder();
        let write = {
            let meter = Arc::clone(&self.meter);
            move |state: &JobState, uses: &BTreeMap<String, parallaxcraft_coord::speed::KindUse>| {
                let Some(folder) = &folder else { return };
                let measured = match meter.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref()
                {
                    Some(clock) => estimate::history::Measured { run, ..clock.measured(state, uses) },
                    None => return,
                };
                if let Err(e) = estimate::SpeedHistory::add(folder, &measured) {
                    eprintln!("engine: the speed history in {} is not written: {e}", folder.display());
                }
            }
        };
        let write_at_end = write.clone();
        self.coord.set_checkpoint(Some(Box::new(write)));
        let ran = self.coord.run(job, &planner, &worker, &self.node, cancel);
        self.coord.set_checkpoint(None);
        // What the run had, for its report (pxc-kq0w): every stage's resolved settings and the
        // node's budgets, so that two measured runs show any difference but the one under test.
        let stages = self.coord.head(job).map_or_else(BTreeMap::new, |head| {
            head.stages
                .iter()
                .filter_map(|s| Some((s.spec.id.clone(), planner.resolved_settings(&s.spec)?)))
                .collect()
        });
        self.resolved = Some(Resolved { job, stages, run: run_settings });
        if let Ok(state) = self.coord.job(job) {
            write_at_end(state, &self.coord.class_uses(job));
        }
        let clock = self.meter.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        self.first_estimate = clock.and_then(|c| c.first().cloned());
        // The runners stay for the next job when the job left nothing in flight (after an
        // error the worker and its runners end, as before).
        if let (Ok(()), Execution::Processes { runners, .. }) = (&ran, &self.execution) {
            runners.keep(worker);
        }
        ran?;
        self.gpu_offer = offer;
        Ok(())
    }

    /// Cancels a job.
    pub fn cancel_job(&mut self, job: JobId) -> Result<(), EngineError> {
        self.writable()?;
        Ok(self.coord.cancel(job)?)
    }

    /// Resumes a paused job (it runs at the next [`Engine::run_job`]).
    pub fn resume_job(&mut self, job: JobId) -> Result<(), EngineError> {
        self.writable()?;
        Ok(self.coord.resume(job)?)
    }

    /// The rights that a job keeps come back for its resume only when each root is the same
    /// directory as before, by its stored identity: else the reason, and the job stays paused.
    pub fn restore_rights(&self, job: JobId) -> Result<Result<(), String>, EngineError> {
        let (_, kept) = rights::parse_request(&String::from_utf8_lossy(&self.coord.request(job)?))
            .map_err(|e| EngineError::Refused(format!("the request of job {job}: {e}")))?;
        Ok(kept.map_or(Ok(()), |k| k.restore()))
    }

    /// The estimate of a workflow on this project with this engine's budget and execution: a
    /// dry twin of the project runs it ([`Engine::open_dry`]).
    pub fn preflight(
        &self,
        workflow: &Workflow,
        request_id: &str,
        hash: &str,
    ) -> Result<parallaxcraft_commands::estimate::EstimateReport, EngineError> {
        let slot = DrySlot::default();
        let mut twin =
            Engine::open_dry(self.project().path(), &self.node, self.execution.clone(), slot.clone())?;
        twin.admission = self.admission.clone();
        twin.rights = self.rights.clone();
        twin.threads_gpu = self.threads_gpu.clone();
        twin.given_offer = self.given_offer.clone();
        twin.machine = self.machine.clone();
        twin.scratch = self.scratch.clone();
        twin.store_budget = self.store_budget;
        twin.run_workflow(workflow, request_id, hash, &AtomicBool::new(false))?;
        let estimate = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        Ok(estimate.unwrap_or_default())
    }

    /// Runs a validated workflow on this project: request record, setup edits, job, run.
    pub fn run_workflow(
        &mut self,
        workflow: &Workflow,
        request_id: &str,
        hash: &str,
        cancel: &AtomicBool,
    ) -> Result<WorkflowRun, EngineError> {
        // What the switched-off steps pass on: a request with none to pass on is refused
        // before its first project edit and its request record (app §2.7 W7).
        {
            let (_, head) = self.project().current_head()?;
            switched_off::bind(workflow, &head)?;
        }
        // A known shortfall of the work that must run stops the start before the first edit,
        // with the options this build has (plans/fv/jobs.md §4.12; D12.2). A retry of a request
        // that has its job runs on.
        if self.dry.is_none() && self.coord.job_of_request(request_id).is_none() {
            let e = self.preflight(workflow, request_id, hash)?;
            if !e.shortfalls.is_empty() {
                let options = e.options.iter().map(|o| format!("; option: {o}")).collect::<String>();
                return Err(EngineError::Refused(format!("{}{options}", e.shortfalls.join("; "))));
            }
        }
        self.accept_request(request_id, "pipeline.run", hash)?;
        let mut edits = Vec::new();
        for step in &workflow.setup {
            let op = format!("{request_id}/{}", step.id());
            match step {
                SetupStep::AddImages { id, folder, files } => {
                    let revision = self.add_images(folder, files, &op)?;
                    edits.push(EditReport {
                        step: id.clone(),
                        kind: "add_images".into(),
                        revision: revision.to_hex(),
                        changed: true,
                        value: None,
                        max: None,
                    });
                }
                SetupStep::ExcludeImages { id, labels, exclude } => {
                    let (revision, changed, count) = self.exclude_images(labels, *exclude, &op)?;
                    edits.push(EditReport {
                        step: id.clone(),
                        kind: if *exclude { "exclude_images" } else { "include_images" }.into(),
                        revision: revision.to_hex(),
                        changed,
                        value: Some(count.to_string()),
                        max: None,
                    });
                }
                SetupStep::WorkVolume { id, component, centre, extents, rotation } => {
                    let numbers = frame::BoxNumbers {
                        centre: parse_numbers("centre", centre)?,
                        extents: parse_numbers("extents", extents)?,
                        rotation: parse_numbers("rotation", rotation)?,
                    };
                    let saved = self.save_work_volume(*component, numbers, None, &op)?;
                    edits.push(EditReport {
                        step: id.clone(),
                        kind: "work_volume".into(),
                        revision: saved.revision.to_hex(),
                        changed: saved.changed,
                        value: Some(format!("component {}", saved.component)),
                        max: None,
                    });
                }
                SetupStep::ModelOrientation { id, component, rotation } => {
                    let turn = match rotation {
                        Some(text) => Some(
                            parallaxcraft_commands::moves::parse_turn(text).map_err(EngineError::Refused)?,
                        ),
                        None => None,
                    };
                    let saved = self.save_model_orientation(*component, turn, None, &op)?;
                    edits.push(EditReport {
                        step: id.clone(),
                        kind: "model_orientation".into(),
                        revision: saved.revision.to_hex(),
                        changed: saved.changed,
                        value: Some(format!("component {}", saved.component)),
                        max: None,
                    });
                }
                SetupStep::ImportMasks { id, import } => {
                    let made = self.import_masks(import.as_ref(), &op)?;
                    edits.push(Self::setup_report(id, "import_masks", made));
                }
                SetupStep::SplitSensor { id, sensor, by, images } => {
                    let edit = sensors::split(sensor.clone(), by.as_deref(), images)?;
                    let made = self.edit_sensors(&edit, &op)?;
                    edits.push(Self::setup_report(id, "split_sensor", made));
                }
                SetupStep::MergeSensors { id, sensors: merged, into } => {
                    let edit = SensorEdit::Merge { sensors: merged.clone(), into: into.clone() };
                    let made = self.edit_sensors(&edit, &op)?;
                    edits.push(Self::setup_report(id, "merge_sensors", made));
                }
                SetupStep::AssignImages { id, images, sensor } => {
                    let edit = SensorEdit::Assign { images: images.clone(), sensor: sensor.clone() };
                    let made = self.edit_sensors(&edit, &op)?;
                    edits.push(Self::setup_report(id, "assign_images", made));
                }
                SetupStep::SetSensor { id, sensor, setup } => {
                    let edit = self.sensor_setup_edit(sensor.as_deref(), setup)?;
                    let made = self.edit_sensors(&edit, &op)?;
                    edits.push(Self::setup_report(id, "set_sensor", made));
                }
                SetupStep::SaveSetting { id, stage, key, value, max } => {
                    if key != CONFIDENCE_THRESHOLD_KEY {
                        return Err(EngineError::Refused(format!("{stage} has no saved setting {key}")));
                    }
                    let refuse = |e: ThresholdError| EngineError::Refused(format!("step {id}: {e}"));
                    let threshold = ConfidenceThreshold::from_text(value).map_err(refuse)?;
                    let max =
                        max.as_deref().map(ConfidenceThreshold::from_text).transpose().map_err(refuse)?;
                    let filter = ConfidenceFilter::new(threshold, max).map_err(refuse)?;
                    let saved = self.save_confidence_threshold(filter, None, &op)?;
                    edits.push(EditReport {
                        step: id.clone(),
                        kind: "confidence_threshold".into(),
                        revision: saved.revision.to_hex(),
                        changed: saved.changed,
                        value: Some(value.clone()),
                        max: saved.max.map(|m| m.to_string()),
                    });
                }
            }
        }
        // Bound again from the head after the setup edits: the revision the job pins.
        let (_, head) = self.project().current_head()?;
        let (steps, pinned) = switched_off::bind(workflow, &head)?;
        let request = JobRequest { request_id: request_id.into(), steps, pinned };
        let policy = match workflow.on_failure {
            OnFailure::Stop => FailurePolicy::Stop,
            OnFailure::Continue => FailurePolicy::Continue,
        };
        let job = self.start_job(&request, policy)?;
        self.run_job_with(job, cancel, workflow.gpu.as_ref())?;
        Ok(WorkflowRun { job, edits })
    }

    /// Runs the ingest step alone on the current head (`images.ingest`). Refused when the block
    /// has no source folder.
    pub fn ingest(
        &mut self,
        request_id: &str,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        let (_, revision) = self.project().current_head()?;
        if revision.block(1).is_none_or(|b| b.sources.is_empty()) {
            return Err(EngineError::Refused("the block has no source folder: add images first".into()));
        }
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "ingest".into(),
            stage: "c01".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request =
            JobRequest { request_id: request_id.into(), steps: vec![step], pinned: BTreeMap::new() };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the optional image quality step alone on the current image inventory of the head
    /// (`images.quality`). Refused when the block has no image inventory.
    pub fn image_quality(&mut self, request_id: &str, cancel: &AtomicBool) -> Result<JobId, EngineError> {
        self.run_on_inventory(
            request_id,
            "quality",
            &parallaxcraft_pipeline::info::C01Q,
            BTreeMap::new(),
            cancel,
        )
    }

    /// Runs the match step alone on the current image inventory of the head (`images.match`),
    /// with the step parameters of [`parallaxcraft_pipeline::info::C02`]. Refused
    /// when the block has no image inventory.
    pub fn match_images(
        &mut self,
        request_id: &str,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        self.run_on_inventory(request_id, "match", &parallaxcraft_pipeline::info::C02, params, cancel)
    }

    /// Runs the step `id` of a stage that reads only the image inventory, on the current one.
    fn run_on_inventory(
        &mut self,
        request_id: &str,
        id: &str,
        stage: &parallaxcraft_pipeline::info::StageInfo,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        let (_, revision) = self.project().current_head()?;
        let inventory = revision
            .block(1)
            .and_then(|b| b.current_product(parallaxcraft_pipeline::info::C01.output, "block"))
            .map(|p| p.header)
            .ok_or_else(|| {
                EngineError::Refused("the block has no image inventory: ingest the images first".into())
            })?;
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: id.into(),
            stage: stage.id.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([("c01".to_string(), inventory)]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the orient step alone on the current image inventory and matches of the head
    /// (`images.orient`) with the checked step parameters. Refused when the block has no
    /// inventory or no matches.
    pub fn orient_images(
        &mut self,
        request_id: &str,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        let (_, revision) = self.project().current_head()?;
        let current = |product: &str| {
            revision.block(1).and_then(|b| b.current_product(product, "block")).map(|p| p.header)
        };
        let inventory = current(parallaxcraft_pipeline::info::C01.output).ok_or_else(|| {
            EngineError::Refused("the block has no image inventory: ingest the images first".into())
        })?;
        let matches = current(parallaxcraft_pipeline::info::C02.output)
            .ok_or_else(|| EngineError::Refused("the block has no matches: match the images first".into()))?;
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "orient".into(),
            stage: "c03".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([("c01".to_string(), inventory), ("c02".to_string(), matches)]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the depth step (C5) alone (`depth_maps.build`) on the current image inventory, the
    /// current orientation, and the model frame of the head. The step parameters are checked by
    /// the specs of C5. `expected` is the revision the caller saw: a head with another
    /// orientation or model frame is a [`EngineError::Conflict`]. Refused when the block has no
    /// image inventory, no orientation, or no model frame (a frame made for another orientation
    /// is refused by the stage).
    pub fn build_depth_maps(
        &mut self,
        request_id: &str,
        params: BTreeMap<String, String>,
        expected: Option<&ContentHash>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C01, C03, C04, C05};
        let params = C05.checked_params(params).map_err(EngineError::Refused)?;
        let (head_hash, revision) = self.project().current_head()?;
        // A retry of a request that has its job is not checked again: the job is the answer.
        if self.coord.job_of_request(request_id).is_none() {
            self.check_basis(expected, head_hash, &revision, "build the depth maps")?;
        }
        let block =
            revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
        let inventory = block.current_product(C01.output, "block").map(|p| p.header).ok_or_else(|| {
            EngineError::Refused("the block has no image inventory: ingest the images first".into())
        })?;
        let orientation = block.current_product(C03.output, "block").map(|p| p.header).ok_or_else(|| {
            EngineError::Refused("the block has no orientation: orient the images first".into())
        })?;
        let frame = block.state.get(C04.output).map(|s| s.value).ok_or_else(|| {
            EngineError::Refused("the block has no model frame: set the model frame first".into())
        })?;
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "depth".into(),
            stage: "c05".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([
                ("c01".to_string(), inventory),
                ("c03".to_string(), orientation),
                ("c04".to_string(), frame),
            ]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the orthomosaic step alone (`orthomosaic.make`): it reads the current image inventory,
    /// the model frame, and one current surface of the head. `decimated` chooses the surface:
    /// none takes the decimated surface when the block has one, else the full one. `params` are
    /// the step parameters, checked by the specs of C10. Refused when an input is missing.
    pub fn make_orthomosaic(
        &mut self,
        request_id: &str,
        decimated: Option<bool>,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C01, C04, C08, C09};
        let (_, revision) = self.project().current_head()?;
        let block =
            revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
        let inventory = block.current_product(C01.output, "block").map(|p| p.header).ok_or_else(|| {
            EngineError::Refused("the block has no image inventory: ingest the images first".into())
        })?;
        let frame = block.state.get(C04.output).map(|s| s.value).ok_or_else(|| {
            EngineError::Refused("the block has no model frame: set the model frame first".into())
        })?;
        let full = block.current_product(C08.output, "block").map(|p| p.header);
        let reduced = block.current_product(C09.output, "block").map(|p| p.header);
        let (read, surface) = match decimated {
            Some(true) => ("c09", reduced),
            Some(false) => ("c08", full),
            None if reduced.is_some() => ("c09", reduced),
            None => ("c08", full),
        };
        let surface = surface.ok_or_else(|| {
            EngineError::Refused(format!(
                "the block has no current {} surface: make it first",
                if read == "c09" { "decimated" } else { "full" }
            ))
        })?;
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "orthomosaic".into(),
            stage: "c10".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([
                ("c01".to_string(), inventory),
                ("c04".to_string(), frame),
                (read.to_string(), surface),
            ]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the dense cloud step (C6) on a depth product: the given header, else the one current
    /// depth product of the block. The step parameters are checked by the specs of C6.
    pub fn dense_cloud(
        &mut self,
        request_id: &str,
        depth: Option<ContentHash>,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        let params =
            parallaxcraft_pipeline::info::C06.checked_params(params).map_err(EngineError::Refused)?;
        let depth = match depth {
            Some(d) => d,
            None => self.current_depth()?,
        };
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "dense_cloud".into(),
            stage: "c06".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: [("c05".to_string(), depth)].into(),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the point export step alone (`points.export`): the dense cloud given by its header,
    /// else the one current dense cloud of the head, with the model frame of the head and the
    /// step parameters `params` of C11 (checked by their specs), exported to the folder `output`.
    /// With `source = tie_points` the step reads the tie points of the orientation that the model
    /// frame belongs to, and no cloud is named. Refused when an input is missing.
    pub fn export_points(
        &mut self,
        request_id: &str,
        cloud: Option<ContentHash>,
        params: BTreeMap<String, String>,
        output: PathBuf,
        replace: bool,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C04, C11};
        let params = C11.checked_params(params).map_err(EngineError::Refused)?;
        let (_, revision) = self.project().current_head()?;
        let block =
            revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
        let frame = block.state.get(C04.output).map(|s| s.value).ok_or_else(|| {
            EngineError::Refused("the block has no model frame: set the model frame first".into())
        })?;
        let source = if parallaxcraft_pipeline::info::point_source_read(&params) == "c03" {
            if cloud.is_some() {
                return Err(EngineError::Refused(
                    "cloud: the tie point source reads the orientation of the model frame, not a cloud"
                        .into(),
                ));
            }
            let state = parallaxcraft_pipeline::stages::c04_model_frame::read_state(
                self.project().store(),
                &frame,
            )
            .map_err(|e| EngineError::Refused(format!("the model frame state cannot be read: {e:?}")))?;
            ("c03", state.orientation)
        } else {
            ("c06", self.export_cloud(block, cloud)?)
        };
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "export_points".into(),
            stage: C11.id.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: Some(parallaxcraft_pipeline::workflow::Output { path: output, replace }),
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([(source.0.to_string(), source.1), ("c04".to_string(), frame)]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// The dense cloud of a point export or a height field: the one named, else the one current
    /// dense cloud of the block.
    fn export_cloud(
        &self,
        block: &parallaxcraft_project::revision::Block,
        cloud: Option<ContentHash>,
    ) -> Result<ContentHash, EngineError> {
        use parallaxcraft_pipeline::info::C06;
        Ok(match cloud {
            Some(c) => c,
            None => {
                let current: Vec<ContentHash> = block
                    .products
                    .iter()
                    .filter(|p| p.current && p.kind == C06.output)
                    .map(|p| p.header)
                    .collect();
                match current.as_slice() {
                    [one] => *one,
                    [] => {
                        return Err(EngineError::Refused(
                            "the block has no current dense cloud: make it first".into(),
                        ));
                    }
                    many => {
                        let names: Vec<String> = many.iter().map(ContentHash::to_hex).collect();
                        return Err(EngineError::Refused(format!(
                            "the block has {} current dense clouds (one per component): name one ({})",
                            many.len(),
                            names.join(", ")
                        )));
                    }
                }
            }
        })
    }

    /// The one current depth product of the block, else a refusal that says what to do.
    fn current_depth(&self) -> Result<ContentHash, EngineError> {
        let (_, revision) = self.project().current_head()?;
        let current: Vec<ContentHash> = revision
            .block(1)
            .map(|b| {
                b.products.iter().filter(|p| p.current && p.kind == "depth_maps").map(|p| p.header).collect()
            })
            .unwrap_or_default();
        match current.as_slice() {
            [one] => Ok(*one),
            [] => Err(EngineError::Refused(
                "the block has no current depth product: make the depth maps first".into(),
            )),
            many => {
                let names: Vec<String> = many.iter().map(ContentHash::to_hex).collect();
                Err(EngineError::Refused(format!(
                    "the block has {} current depth products (one per component): name one ({})",
                    many.len(),
                    names.join(", ")
                )))
            }
        }
    }

    /// Runs the mesh step (C8) on a depth product: the given header, else the one current depth
    /// product of the block. A height field (`surface_type = height_field`) reads a dense cloud
    /// instead (the given header, else the one current dense cloud) and the block's model frame.
    /// The step parameters are checked by the specs of C8.
    pub fn surface(
        &mut self,
        request_id: &str,
        depth: Option<ContentHash>,
        cloud: Option<ContentHash>,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C04, C08, height_field};
        let params = C08.checked_params(params).map_err(EngineError::Refused)?;
        let pinned: BTreeMap<String, ContentHash> = if height_field(&params) {
            if depth.is_some() {
                return Err(EngineError::Refused(
                    "depth: a height field reads a dense cloud (cloud), not the depth maps".into(),
                ));
            }
            let (_, revision) = self.project().current_head()?;
            let block =
                revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
            let frame = block.state.get(C04.output).map(|s| s.value).ok_or_else(|| {
                EngineError::Refused("the block has no model frame: a height field needs its up axis".into())
            })?;
            let cloud = self.export_cloud(block, cloud)?;
            [("c04".to_string(), frame), ("c06".to_string(), cloud)].into()
        } else {
            if cloud.is_some() {
                return Err(EngineError::Refused(
                    "cloud: the surface of any shape reads the depth maps; a cloud is read by surface_type = height_field"
                        .into(),
                ));
            }
            let depth = match depth {
                Some(d) => d,
                None => self.current_depth()?,
            };
            [("c05".to_string(), depth)].into()
        };
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "mesh".into(),
            stage: "c08".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest { request_id: request_id.into(), steps: vec![step], pinned };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the decimation step (C9) on a full surface: the given product header, else the one
    /// current surface of the block. The step parameters (the face budget) are checked by the
    /// specs of C9 before any job.
    pub fn decimate(
        &mut self,
        request_id: &str,
        surface: Option<ContentHash>,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C08, C09};
        let params = C09.checked_params(params).map_err(EngineError::Refused)?;
        let surface = match surface {
            Some(s) => s,
            None => {
                let (_, revision) = self.project().current_head()?;
                let current: Vec<ContentHash> = revision
                    .block(1)
                    .map(|b| {
                        b.products
                            .iter()
                            .filter(|p| p.current && p.kind == C08.output)
                            .map(|p| p.header)
                            .collect()
                    })
                    .unwrap_or_default();
                match current.as_slice() {
                    [one] => *one,
                    [] => {
                        return Err(EngineError::Refused(
                            "the block has no current surface: make the surface first".into(),
                        ));
                    }
                    many => {
                        let names: Vec<String> = many.iter().map(ContentHash::to_hex).collect();
                        return Err(EngineError::Refused(format!(
                            "the block has {} current surfaces (one per component): name one ({})",
                            many.len(),
                            names.join(", ")
                        )));
                    }
                }
            }
        };
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "decimate".into(),
            stage: C09.id.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: [(C08.id.to_string(), surface)].into(),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// The model frame state of the head, which an export binds (formats §3.8).
    fn bound_model_frame(&self) -> Result<ContentHash, EngineError> {
        use parallaxcraft_pipeline::info::C04;
        let (_, revision) = self.project().current_head()?;
        let block =
            revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
        block.state.get(C04.output).map(|s| s.value).ok_or_else(|| {
            EngineError::Refused("the block has no model frame: set the model frame first".into())
        })
    }

    /// Runs the raster export step alone (`orthomosaic.export`): the orthomosaic given by its
    /// header, else the one current orthomosaic of the head, with the model frame of the head,
    /// exported to the new folder `output`. The step parameters are checked by the specs of C13
    /// before any job. Refused when an input is missing.
    pub fn export_raster(
        &mut self,
        request_id: &str,
        orthomosaic: Option<ContentHash>,
        params: BTreeMap<String, String>,
        output: PathBuf,
        replace: bool,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C04, C10, C13};
        let params = C13.checked_params(params).map_err(EngineError::Refused)?;
        let frame = self.bound_model_frame()?;
        let ortho = match orthomosaic {
            Some(o) => o,
            None => {
                let (_, revision) = self.project().current_head()?;
                let current: Vec<ContentHash> = revision
                    .block(1)
                    .map(|b| {
                        b.products
                            .iter()
                            .filter(|p| p.current && p.kind == C10.output)
                            .map(|p| p.header)
                            .collect()
                    })
                    .unwrap_or_default();
                match current.as_slice() {
                    [one] => *one,
                    [] => {
                        return Err(EngineError::Refused(
                            "the block has no current orthomosaic: make it first".into(),
                        ));
                    }
                    many => {
                        let names: Vec<String> = many.iter().map(ContentHash::to_hex).collect();
                        return Err(EngineError::Refused(format!(
                            "the block has {} current orthomosaics: name one ({})",
                            many.len(),
                            names.join(", ")
                        )));
                    }
                }
            }
        };
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "export_raster".into(),
            stage: C13.id.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: Some(parallaxcraft_pipeline::workflow::Output { path: output, replace }),
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([(C10.id.to_string(), ortho), (C04.id.to_string(), frame)]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// Runs the surface export step alone (`surface.export`): the full surface (C8) or the
    /// decimated surface (C9) of the head (`decimated`: none takes the decimated surface when
    /// the block has one, else the full one), with the model frame of the head, exported to the
    /// new folder `output`. The step parameters are checked by the specs of C13S before any job
    /// (a glTF with no scale is refused here).
    pub fn export_surface(
        &mut self,
        request_id: &str,
        decimated: Option<bool>,
        params: BTreeMap<String, String>,
        output: PathBuf,
        replace: bool,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C04, C08, C09, C13S};
        let params = C13S.checked_params(params).map_err(EngineError::Refused)?;
        let frame = self.bound_model_frame()?;
        let (_, revision) = self.project().current_head()?;
        let block =
            revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
        let full = block.current_product(C08.output, "block").map(|p| p.header);
        let reduced = block.current_product(C09.output, "block").map(|p| p.header);
        let (read, surface) = match decimated {
            Some(true) => (C09.id, reduced),
            Some(false) => (C08.id, full),
            None if reduced.is_some() => (C09.id, reduced),
            None => (C08.id, full),
        };
        let surface = surface.ok_or_else(|| {
            EngineError::Refused(format!(
                "the block has no current {} surface: make it first",
                if read == C09.id { "decimated" } else { "full" }
            ))
        })?;
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "export_surface".into(),
            stage: C13S.id.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: Some(parallaxcraft_pipeline::workflow::Output { path: output, replace }),
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([(read.to_string(), surface), (C04.id.to_string(), frame)]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }

    /// The result object of a job, with the usable-content counts of its products.
    pub fn report(&self, job: JobId) -> CommandResult {
        let state = match self.coord.job(job) {
            Ok(state) => state,
            Err(e) => return CommandResult::refused("job.status", Status::Failed, e.to_string()),
        };
        let mut result = report_of(state);
        for stage in &mut result.stages {
            let paths = self.coord.exported_paths(job, &stage.step);
            stage.files = paths.iter().map(|p| p.display().to_string()).collect();
        }
        // Why a GPU kernel is off (plans/speed.md §S2 rule 3).
        if let Some(offer) = &self.gpu_offer {
            result.warnings.extend(offer.notices.iter().map(|n| format!("gpu: {n}")));
        }
        self.add_speed(job, &mut result);
        if let Some(r) = self.resolved.as_ref().filter(|r| r.job == job) {
            for stage in &mut result.stages {
                stage.settings = r.stages.get(&stage.step).cloned().unwrap_or_default();
            }
            result.run_settings = r.run.clone();
        }
        let store = self.project().store();
        for stage in &result.stages {
            let Some(header) =
                stage.published.as_deref().and_then(|h| h.parse::<parallaxcraft_types::ContentHash>().ok())
            else {
                continue;
            };
            let read =
                parallaxcraft_store::ArtifactStore::get(store, &header, &parallaxcraft_store::READ_BUDGET);
            let Ok(content) = read.map_err(|e| e.to_string()).and_then(|b| {
                parallaxcraft_artifact::product::ProductContent::decode(&header, &b)
                    .map_err(|e| e.to_string())
            }) else {
                continue;
            };
            for (key, value) in &content.usable {
                if let Some(n) = parallaxcraft_types::u64_text::parse(value) {
                    result.counts.insert(format!("{}.{key}", stage.step), n);
                }
            }
        }
        // The export steps: the summary of their checked set (files, counts, warnings, frame,
        // shift); a step whose summary has no facts shows its files in its stage row only.
        for s in &state.stages {
            let is_export = parallaxcraft_pipeline::info::stage_info(&s.spec.kind)
                .is_some_and(|i| i.step == parallaxcraft_pipeline::info::StepKind::Export);
            let published = matches!(s.end, Some(StageOutcome::Ok { .. } | StageOutcome::Partial { .. }));
            if !(is_export && published) {
                continue;
            }
            let export = format!("{}/{}", s.spec.id, export_set::EXPORT_TASK);
            let Some(output) = state
                .active_tasks(s)
                .find(|t| t.spec.id.as_str() == export)
                .and_then(|t| t.commit.as_ref().map(|c| c.output))
            else {
                continue;
            };
            let Ok(export_set::ExportOutcome::Checked(checked)) = export_set::read_outcome(store, &output)
            else {
                continue;
            };
            let summary = checked.summary;
            if summary.facts.is_empty() {
                continue;
            }
            for (key, n) in &summary.counts {
                result.counts.insert(format!("{}.{key}", s.spec.id), *n);
            }
            result.warnings.extend(summary.warnings.iter().map(|w| format!("{}: {w}", s.spec.id)));
            result.exports.push(parallaxcraft_commands::ExportReport {
                step: s.spec.id.clone(),
                files: summary.files.iter().map(|(name, _)| name.clone()).collect(),
                facts: summary.facts.clone(),
            });
        }
        result
    }

    /// Runs the camera export step alone (`cameras.export`): it reads the current image list,
    /// orientation, and model frame of the head and writes a new folder at `destination`.
    /// `params` are the step parameters of `info::C12`, checked. Refused when an input is
    /// missing.
    pub fn export_cameras(
        &mut self,
        request_id: &str,
        destination: PathBuf,
        replace: bool,
        params: BTreeMap<String, String>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        use parallaxcraft_pipeline::info::{C01, C03, C04, C12};
        let params = C12.checked_params(params).map_err(EngineError::Refused)?;
        let (_, revision) = self.project().current_head()?;
        let block =
            revision.block(1).ok_or_else(|| EngineError::Refused("the project has no block".into()))?;
        let inventory = block.current_product(C01.output, "block").map(|p| p.header).ok_or_else(|| {
            EngineError::Refused("the block has no image inventory: ingest the images first".into())
        })?;
        let orientation = block.current_product(C03.output, "block").map(|p| p.header).ok_or_else(|| {
            EngineError::Refused("the block has no orientation: orient the images first".into())
        })?;
        let frame = block.state.get(C04.output).map(|s| s.value).ok_or_else(|| {
            EngineError::Refused("the block has no model frame: set the model frame first".into())
        })?;
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "cameras".into(),
            stage: "c12".into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params,
            output: Some(parallaxcraft_pipeline::workflow::Output { path: destination, replace }),
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([
                ("c01".to_string(), inventory),
                ("c03".to_string(), orientation),
                ("c04".to_string(), frame),
            ]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }
}

/// The resolved settings of a job's run (pxc-kq0w): by step, and of the run.
#[derive(Debug, Clone)]
struct Resolved {
    job: JobId,
    stages: BTreeMap<String, BTreeMap<String, String>>,
    run: BTreeMap<String, String>,
}

/// The run settings of a report ([`CommandResult::run_settings`]): the GPU setting and device,
/// the node budget the stages plan by, and where each budget came from.
fn run_settings(
    setting: &GpuSetting,
    offer: Option<&gpu::GpuOffer>,
    budget: &parallaxcraft_types::Resources,
    slots: usize,
    execution: &Execution,
) -> BTreeMap<String, String> {
    use parallaxcraft_worker::admission::{machine_memory, memory_setting, slots_setting};
    let mut out = BTreeMap::new();
    let mut put = |k: &str, v: String| {
        out.insert(k.to_string(), v);
    };
    put("gpu", setting.to_string());
    put("gpu.device", offer.and_then(|o| o.device.as_ref()).map_or_else(|| "none".to_string(), |d| d.line()));
    // Each GPU slot with its budget, when the run has several (plans/fv/jobs.md §4.7 "GPU slots").
    if let Some(o) = offer.filter(|o| o.slots.len() > 1) {
        for (k, slot) in o.slots.iter().enumerate() {
            put(&format!("gpu.slot.{k}"), format!("{} {}", slot.device.line(), slot.memory));
        }
    }
    put("gpu.cpu_in_gpu_steps", parallaxcraft_gpu::setting::cpu_in_gpu_steps().unwrap_or(true).to_string());
    put(
        "execution",
        match execution {
            Execution::Processes { .. } => format!("processes, {slots} slots"),
            Execution::Threads { .. } => format!("threads, {slots} slots"),
        },
    );
    put("budget.cpu", budget.cpu.to_string());
    put(
        "budget.cpu.source",
        if matches!(slots_setting(), Ok(Some(n)) if n < slots) { "setting" } else { "machine" }.into(),
    );
    put("budget.memory", budget.memory.to_string());
    put(
        "budget.memory.source",
        if matches!(memory_setting(), Ok(Some(b)) if b < machine_memory()) {
            "setting"
        } else {
            parallaxcraft_store::memory::physical_memory_source()
        }
        .into(),
    );
    put("budget.scratch", budget.scratch.to_string());
    put("budget.gpu_memory", budget.gpu_memory.to_string());
    put("budget.unified", budget.unified.to_string());
    let source = offer.and_then(|o| o.budget.as_ref()).map_or("none", |b| match b.source {
        parallaxcraft_gpu::budget::Source::Setting => "setting",
        parallaxcraft_gpu::budget::Source::Probe => "probe",
        parallaxcraft_gpu::budget::Source::Table => "table",
    });
    put("budget.gpu_memory.source", source.into());
    out
}

impl Engine {
    /// The times of the stages that ran in this process (plans/speed.md §S7), with their
    /// effective step parameters.
    fn add_speed(&self, job: JobId, result: &mut CommandResult) {
        use parallaxcraft_commands::speed::{CacheState, StageSpeed};
        let timings = self.coord.timings(job);
        let request = self
            .coord
            .request(job)
            .ok()
            .and_then(|text| rights::parse_request(&String::from_utf8_lossy(&text)).ok())
            .map(|(request, _)| request);
        for stage in &mut result.stages {
            let Some(t) = timings.get(&stage.step) else { continue };
            let Some(wall_ms) = t.wall_ms else { continue };
            let cache = if t.reused {
                CacheState::Reused
            } else if t.hits > 0 && t.attempts == 0 {
                CacheState::Cached
            } else if t.hits > 0 {
                CacheState::PartlyCached
            } else {
                CacheState::Computed
            };
            let settings = request
                .as_ref()
                .and_then(|r| r.steps.iter().find(|s| s.id == stage.step))
                .map(|s| s.params.clone())
                .unwrap_or_default();
            stage.speed = Some(StageSpeed {
                wall_ms,
                own_ms: t.own_ms,
                task_wall_ms: t.task_wall_ms,
                cpu_ms: t.cpu_ms,
                gpu_ms: t.gpu_ms,
                gpu_pass_ms: t.gpu_pass_ms,
                read_bytes: t.read_bytes,
                written_bytes: t.written_bytes,
                peak_memory_bytes: t.peak_memory_bytes,
                startup_ms: t.startup_ms,
                runner_starts: t.runner_starts,
                files_created: t.files_created,
                syncs: t.syncs,
                sync_ms: t.sync_ms,
                io_ms: t.io_ms,
                // Where its tasks ran (`ran_on`, plans/speed.md §S2 rule 3), as the stage reports it.
                device: stage.ran_on.clone(),
                variant: t.variant(),
                cache,
                attempts: t.attempts,
                hits: t.hits,
                settings,
            });
        }
    }
}

/// The status of a job result as the commands give it.
fn status_of(status: JobStatus) -> Status {
    match status {
        JobStatus::Ok => Status::Ok,
        JobStatus::Partial => Status::Partial,
        JobStatus::Running => Status::Running,
        JobStatus::Failed => Status::Failed,
        JobStatus::Paused => Status::Paused,
        JobStatus::Cancelled => Status::Cancelled,
    }
}

/// The result object of a job state.
pub fn report_of(state: &JobState) -> CommandResult {
    let mut result = CommandResult::new("job.status", status_of(state.status()));
    result.job = Some(state.job.to_string());
    result.request_id = Some(state.request_id.clone());
    if let Some(p) = &state.pause {
        let task = p.task.as_ref().map(|t| format!(" (task {t})")).unwrap_or_default();
        result.reasons.push(format!("paused: {:?}{task}: {}", p.reason, p.detail));
    }
    for s in &state.stages {
        let tasks: Vec<_> = state.active_tasks(s).collect();
        let failed = tasks
            .iter()
            .filter(|t| {
                state
                    .attempts_of(&t.spec.id)
                    .any(|(_, a)| matches!(a.end, Some(parallaxcraft_jobs::AttemptEnd::Error { .. })))
            })
            .count();
        let (outcome, published, reason) = match &s.end {
            None => ("not_run".to_string(), None, None),
            Some(StageOutcome::Ok { published }) => ("ok".into(), *published, None),
            Some(StageOutcome::Partial { published, limits }) => {
                ("partial".into(), *published, Some(limits.join(", ")))
            }
            Some(StageOutcome::NoValidSolution { reason }) => {
                ("no_valid_solution".into(), None, Some(reason.clone()))
            }
            Some(StageOutcome::DependencyUnusable { upstream }) => {
                ("dependency_unusable".into(), None, Some(format!("upstream {upstream}")))
            }
            Some(StageOutcome::StoppedByPolicy) => ("stopped_by_policy".into(), None, None),
        };
        if let Some(p) = published {
            result.artifacts.push(p.to_hex());
        }
        let stats = gpu::stage_stats(state, &tasks);
        result.stages.push(StageReport {
            step: s.spec.id.clone(),
            stage: s.spec.kind.clone(),
            outcome,
            published: published.map(|p| p.to_hex()),
            reason,
            tasks: tasks.len() as u64,
            committed: tasks.iter().filter(|t| t.commit.is_some()).count() as u64,
            // A cache hit commits without an attempt.
            hits: tasks.iter().filter(|t| t.commit.as_ref().is_some_and(|c| c.attempt.is_none())).count()
                as u64,
            skipped: tasks.iter().filter(|t| t.skip.is_some()).count() as u64,
            with_failed_attempts: failed as u64,
            reused: s.reuse.as_ref().map(|r| format!("{}/{}", r.job, r.stage)),
            files: Vec::new(),
            speed: None,
            ran_on: gpu::ran_on(state, &tasks, &gpu::stage_gpu_kinds(&s.spec.kind))
                .map(|r| r + &gpu::stats_line(&stats)),
            stats,
            settings: BTreeMap::new(),
        });
    }
    result.counts.insert("stages".into(), state.stages.len() as u64);
    result.counts.insert("attempts".into(), state.attempts.len() as u64);
    result
}

/// The in-process client: each command opens its project.
#[derive(Debug)]
pub struct InProcessClient {
    pub node: String,
    pub execution: Execution,
}

/// The result of `images.relink`: the three lists, the counts, and the revision it wrote.
fn relink_result(
    request_id: String,
    found: &relink::RelinkSearch,
    committed: &relink::RelinkCommitted,
) -> CommandResult {
    use parallaxcraft_store::relink::Outcome;
    let mut r = CommandResult::new("images.relink", Status::Ok);
    r.request_id = Some(request_id);
    let mut report = parallaxcraft_commands::RelinkReport {
        folder: found.folder.to_string_lossy().into_owned(),
        ..Default::default()
    };
    for i in &found.images {
        match &i.outcome {
            Outcome::Found { path } => report.found.push((i.label.clone(), path.clone())),
            Outcome::NotFound => report.not_found.push(i.label.clone()),
            Outcome::NotChecked { reason } => report.not_checked.push((i.label.clone(), reason.clone())),
        }
    }
    r.counts.insert("found".into(), report.found.len() as u64);
    r.counts.insert("not_found".into(), report.not_found.len() as u64);
    r.counts.insert("not_checked".into(), report.not_checked.len() as u64);
    r.counts.insert("hashed_files".into(), found.hashed_files);
    r.counts.insert("hashed_bytes".into(), found.hashed_bytes);
    r.counts.insert("search_ms".into(), found.millis);
    if !report.not_checked.is_empty() {
        r.warnings.push(format!(
            "{} images were not checked: the search could not read everything it needed",
            report.not_checked.len()
        ));
    }
    if let Some(revision) = committed.revision {
        r.artifacts.push(revision.to_hex());
        r.edits.push(EditReport {
            step: "images.relink".into(),
            kind: "relink_images".into(),
            revision: revision.to_hex(),
            changed: true,
            value: Some(report.found.len().to_string()),
            max: None,
        });
    }
    r.relink = Some(report);
    r
}

fn error_result(command: &str, e: EngineError) -> CommandResult {
    let status = match &e {
        EngineError::ReadOnly(_) => Status::Unsupported,
        EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
        EngineError::Project(ProjectError::NotAProject(_) | ProjectError::DestinationInUse(_)) => {
            Status::Refused
        }
        _ => Status::Failed,
    };
    CommandResult::refused(command, status, e.to_string())
}

impl Engine {
    /// The job that `text` names: a job id, or the request id of the request that made it
    /// (`job status` and `job cancel` take both, app subplan §3.5).
    pub fn job_of(&self, text: &str) -> Result<JobId, EngineError> {
        if let Some(id) = parallaxcraft_types::u64_text::parse(text) {
            return Ok(JobId(id));
        }
        self.coord.job_of_request(text).map(|j| j.job).ok_or_else(|| {
            EngineError::Refused(format!("{text:?} is not a job id or the request id of a job"))
        })
    }
}

impl InProcessClient {
    fn run(
        &mut self,
        command: Command,
        control: &Arc<JobControl>,
        kept: Option<&JobRights>,
    ) -> Result<CommandResult, EngineError> {
        self.run_maybe_dry(command, control, kept, None)
    }

    /// [`Self::run`], or with `dry` its estimate: every project opens dry
    /// ([`Engine::open_dry`]), and a project that a pipeline file creates is made in the
    /// temporary folder of `dry`.
    fn run_maybe_dry(
        &mut self,
        command: Command,
        control: &Arc<JobControl>,
        kept: Option<&JobRights>,
        dry: Option<&DryRun>,
    ) -> Result<CommandResult, EngineError> {
        // Every project that a command opens for writing gets the client's rights: a job that
        // it makes keeps them.
        let open_write = |path: &Path, node: &str, execution: &Execution, control: &Arc<JobControl>| match dry
        {
            Some(d) => {
                Engine::open_dry(path, node, execution.clone(), d.slot.clone()).map(|e| e.keeping(kept))
            }
            None => control::open_write(path, node, execution, control).map(|e| e.keeping(kept)),
        };
        let node = self.node.clone();
        match command {
            Command::ProjectCreate { path, request_id } => {
                let (engine, created) = Engine::create(
                    &path,
                    &request_table(&request_id, "project.create", ""),
                    &node,
                    self.execution.clone(),
                )?;
                let mut r = CommandResult::new("project.create", Status::Ok);
                r.request_id = Some(request_id);
                if created == Created::Again {
                    r.warnings.push("the request was done before: the project it made is confirmed".into());
                }
                r.counts.insert("epoch".into(), engine.project().epoch().unwrap_or(0));
                Ok(r)
            }
            Command::ProjectOpen { path } => {
                let engine = Engine::open(&path, OpenMode::ReadOnly, &node, self.execution.clone())?;
                let mut r = CommandResult::new("project.open", Status::Ok);
                if let Some(reason) = engine.project().read_only() {
                    r.warnings.push(format!("read-only: {reason:?}"));
                }
                let replay = engine.project().replay_of(&[Stream::Heads])?;
                let (head, revision) = engine.project().current_revision(&replay)?;
                r.artifacts.push(head.to_hex());
                r.counts.insert("jobs".into(), engine.coord.jobs().count() as u64);
                r.counts.insert("epochs".into(), replay.last_epoch());
                let block = revision.block(1);
                r.counts.insert("source_folders".into(), block.map_or(0, |b| b.sources.len() as u64));
                r.counts.insert(
                    "products".into(),
                    block.map_or(0, |b| b.products.iter().filter(|p| p.current).count() as u64),
                );
                Ok(r)
            }
            Command::ImagesAdd { project, folder, files, request_id } => {
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut text = folder.as_os_str().as_encoded_bytes().to_vec();
                for f in &files {
                    text.push(0);
                    text.extend_from_slice(f.as_bytes());
                }
                let hash = parallaxcraft_artifact::plain_hash(&text).to_hex();
                engine.accept_request(&request_id, "images.add", &hash)?;
                let revision = engine.add_images(&folder, &files, &format!("{request_id}/add"))?;
                let mut r = CommandResult::new("images.add", Status::Ok);
                r.request_id = Some(request_id);
                r.edits.push(EditReport {
                    step: "images.add".into(),
                    kind: "add_images".into(),
                    revision: revision.to_hex(),
                    changed: true,
                    value: None,
                    max: None,
                });
                Ok(r)
            }
            Command::ImagesRelink { project, folder, images, request_id } => {
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut text = folder.as_os_str().as_encoded_bytes().to_vec();
                for label in &images {
                    text.push(0);
                    text.extend_from_slice(label.as_bytes());
                }
                let hash = parallaxcraft_artifact::plain_hash(&text).to_hex();
                engine.accept_request(&request_id, "images.relink", &hash)?;
                let found = engine.relink_search(&folder, &images, &control.cancel)?;
                let committed = engine.relink_commit(&found, &format!("{request_id}/relink"))?;
                Ok(relink_result(request_id, &found, &committed))
            }
            Command::ImagesUseChanged { project, images, expected_revision, request_id } => {
                let expected = parse_revision(expected_revision)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!(
                    "use_changed\n{}\n{}",
                    expected.map(|e| e.to_hex()).unwrap_or_default(),
                    images.join("\n")
                );
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "images.use_changed", &hash)?;
                let used = engine.use_changed(&images, expected.as_ref(), &format!("{request_id}/use"))?;
                let mut r = CommandResult::new("images.use_changed", Status::Ok);
                // Its estimate: what the last run with an ingest runs again after the edit.
                if dry.is_some() {
                    if let Some(job) = engine.plan_ingest_again()? {
                        r = engine.report(job);
                        r.command = "images.use_changed".into();
                    } else {
                        r.warnings.push("no run read the photos yet: nothing is known to run again".into());
                    }
                }
                r.request_id = Some(request_id);
                r.artifacts.push(used.revision.to_hex());
                r.counts.insert("images".into(), used.images.len() as u64);
                r.counts.insert("out_of_date".into(), used.out_of_date as u64);
                if used.images.is_empty() {
                    r.warnings.push("no photo is marked \"source changed\": nothing to use".into());
                } else if used.changed {
                    r.warnings.push(format!(
                        "{} current products are out of date: the next run reads the new bytes of {}",
                        used.out_of_date,
                        used.images.iter().map(|(l, _)| l.as_str()).collect::<Vec<_>>().join(", ")
                    ));
                }
                r.edits.push(EditReport {
                    step: "images.use_changed".into(),
                    kind: "use_changed".into(),
                    revision: used.revision.to_hex(),
                    changed: used.changed,
                    value: None,
                    max: None,
                });
                Ok(r)
            }
            Command::PipelineRun { workflow, request_id } => {
                let workflow = match rights::read_workflow(&workflow) {
                    Ok(w) => w,
                    Err(e) => {
                        return Ok(CommandResult::refused("pipeline.run", Status::Refused, e.to_string()));
                    }
                };
                let hash = parallaxcraft_artifact::plain_hash(
                    &parallaxcraft_types::canonical::to_canonical_json(&workflow)
                        .map_err(|e| EngineError::Refused(e.to_string()))?,
                )
                .to_hex();
                // Checks that need the file system, before any project or edit.
                for step in &workflow.setup {
                    let folder = match step {
                        SetupStep::AddImages { id, folder, .. } => Some((id, folder.clone())),
                        SetupStep::ImportMasks { id, import: Some(i) } => {
                            Some((id, PathBuf::from(&i.folder)))
                        }
                        _ => None,
                    };
                    if let Some((id, folder)) = folder
                        && !folder.is_dir()
                    {
                        let reason = format!("step {id}: {} is not a folder", folder.display());
                        return Ok(CommandResult::refused("pipeline.run", Status::Refused, reason));
                    }
                }
                // A new project has no product: a switched-on step that reads a switched-off
                // one is refused before the project is made.
                if workflow.project.mode == ProjectMode::Create
                    && let Err(e) = switched_off::bind(&workflow, &Revision::initial("check"))
                {
                    return Ok(CommandResult::refused("pipeline.run", Status::Refused, e.to_string()));
                }
                let mut engine = match (workflow.project.mode, dry) {
                    // An estimate of a new project plans it in a project of its own, made in a
                    // temporary folder; one that exists is opened dry.
                    (ProjectMode::Create, Some(d)) if !workflow.project.exists() => {
                        let name = workflow.project.path.file_name().unwrap_or_default();
                        let request = request_table(&request_id, "pipeline.run", &hash);
                        let (mut made, _) =
                            Engine::create(&d.folder.join(name), &request, &node, self.execution.clone())?;
                        made.make_dry(d.slot.clone());
                        made.keeping(kept)
                    }
                    (ProjectMode::Create, Some(_)) | (ProjectMode::Open, _) => {
                        open_write(&workflow.project.path, &node, &self.execution, control)?
                    }
                    (ProjectMode::Create, None) => {
                        let request = request_table(&request_id, "pipeline.run", &hash);
                        let created =
                            Engine::create(&workflow.project.path, &request, &node, self.execution.clone())?;
                        control::attach(created.0, control).keeping(kept)
                    }
                };
                let run = engine.run_workflow(&workflow, &request_id, &hash, &control.cancel)?;
                let mut r = engine.report(run.job);
                r.command = "pipeline.run".into();
                r.edits = run.edits;
                Ok(r)
            }
            Command::ImagesExclude { project, images, below_sharpness, request_id } => {
                // The value is checked before the project is opened: a refusal makes no edit.
                let below = below_sharpness
                    .as_deref()
                    .map(|t| match t.parse::<f64>() {
                        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
                        _ => Err(EngineError::Refused(format!(
                            "below_sharpness: {t:?} is not a positive number"
                        ))),
                    })
                    .transpose()?;
                if images.is_empty() && below.is_none() {
                    return Err(EngineError::Refused("name images, or give below_sharpness".into()));
                }
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!("exclude\n{}\n{}", below_sharpness.unwrap_or_default(), images.join("\n"));
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "images.exclude", &hash)?;
                let inventory = engine.head_inventory()?;
                let mut labels = images;
                let mut not_measured = 0;
                if let Some(value) = below {
                    let inventory = inventory.as_ref().ok_or_else(|| {
                        EngineError::Refused("below_sharpness needs the image inventory: ingest first".into())
                    })?;
                    let (_, head) = engine.project().current_head()?;
                    let quality =
                        browse::head_quality(engine.project().store(), &head)?.ok_or_else(|| {
                            EngineError::Refused(
                                "below_sharpness: the image quality step has not run, so no image has a sharpness score: run images.quality first".into(),
                            )
                        })?;
                    let (soft, unknown) = browse::labels_below_sharpness(inventory, &quality, value);
                    labels.extend(soft);
                    not_measured = unknown;
                }
                let mut r =
                    engine.exclusion_result("images.exclude", request_id, &labels, true, inventory)?;
                if not_measured > 0 {
                    r.warnings.push(format!(
                        "{not_measured} images have no sharpness score and were not compared: run images.quality to measure them"
                    ));
                    r.counts.insert("not_measured".into(), not_measured);
                }
                Ok(r)
            }
            Command::ImagesMasks { project, folder, pattern, clear, request_id } => {
                let import = match (folder, clear) {
                    (Some(_), true) => {
                        return Err(EngineError::Refused("give a mask folder, or clear, not both".into()));
                    }
                    (None, false) => return Err(EngineError::Refused("give a mask folder, or clear".into())),
                    (None, true) => None,
                    (Some(f), false) => {
                        let folder = f.to_str().ok_or_else(|| {
                            EngineError::Refused(format!("the mask folder {} is not UTF-8", f.display()))
                        })?;
                        let pattern =
                            pattern.unwrap_or_else(|| parallaxcraft_types::DEFAULT_MASK_PATTERN.into());
                        Some(MaskImport::new(folder.to_string(), pattern).map_err(EngineError::Refused)?)
                    }
                };
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = import.as_ref().map(MaskImport::to_text).unwrap_or_default();
                let hash = parallaxcraft_artifact::plain_hash(format!("masks\n{text}").as_bytes()).to_hex();
                engine.accept_request(&request_id, "images.masks", &hash)?;
                let made = engine.import_masks(import.as_ref(), &format!("{request_id}/edit"))?;
                Ok(Engine::setup_result("images.masks", "import_masks", request_id, made))
            }
            Command::SensorsSplit { project, sensor, by, images, request_id } => {
                let edit = sensors::split(sensor, by.as_deref(), &images)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                sensors::command(&mut engine, "sensors.split", &format!("{edit:?}"), request_id, |_| Ok(edit))
            }
            Command::SensorsMerge { project, sensors: merged, into, request_id } => {
                let edit = SensorEdit::Merge { sensors: merged, into };
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                sensors::command(&mut engine, "sensors.merge", &format!("{edit:?}"), request_id, |_| Ok(edit))
            }
            Command::SensorsAssign { project, images, sensor, request_id } => {
                let edit = SensorEdit::Assign { images, sensor };
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                sensors::command(&mut engine, "sensors.assign", &format!("{edit:?}"), request_id, |_| {
                    Ok(edit)
                })
            }
            Command::SensorsSet {
                project,
                sensor,
                clear,
                model,
                values,
                fixed,
                free,
                focal_mm,
                pixel_mm,
                lens_preset,
                lens_fov,
                request_id,
            } => {
                let args = SetupArgs {
                    clear,
                    model,
                    values,
                    fixed,
                    free,
                    focal_mm,
                    pixel_mm,
                    lens_preset,
                    lens_fov,
                };
                // The arguments are checked before the project is opened: a refusal makes no edit.
                args.apply(&Default::default())
                    .map_err(|e| EngineError::Refused(format!("sensor {sensor:?}: {e}")))?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!("{sensor:?} {args:?}");
                sensors::command(&mut engine, "sensors.set", &key, request_id, |e| {
                    e.sensor_setup_edit(Some(&sensor), &args)
                })
            }
            Command::ImagesInclude { project, images, all, request_id } => {
                if images.is_empty() && !all {
                    return Err(EngineError::Refused("name images, or give all".into()));
                }
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!("include\n{all}\n{}", images.join("\n"));
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "images.include", &hash)?;
                let mut labels = images;
                if all {
                    labels.extend(
                        browse::head_excluded(&engine.project().current_head()?.1)?
                            .labels()
                            .map(str::to_string),
                    );
                }
                let inventory = engine.head_inventory()?;
                let r = engine.exclusion_result("images.include", request_id, &labels, false, inventory)?;
                Ok(r)
            }
            Command::ConfidenceThresholdSave { project, value, max, expected_revision, request_id } => {
                // The range is checked before the project is opened: a refusal makes no edit.
                let threshold = ConfidenceThreshold::new(value)
                    .map_err(|e| EngineError::Refused(format!("value: {e}")))?;
                let max = max
                    .map(ConfidenceThreshold::new)
                    .transpose()
                    .map_err(|e| EngineError::Refused(format!("max: {e}")))?;
                let filter = ConfidenceFilter::new(threshold, max)
                    .map_err(|e| EngineError::Refused(format!("max: {e}")))?;
                let expected = expected_revision
                    .map(|text| {
                        text.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("expected_revision: {text:?} is not a revision"))
                        })
                    })
                    .transpose()?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                // `5` or `5 to 9`: a save without a maximum keeps the key it had before the maximum.
                let key = format!("{filter}/{}", expected.map(|e| e.to_hex()).unwrap_or_default());
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "threshold.save", &hash)?;
                let saved = engine.save_confidence_threshold(
                    filter,
                    expected.as_ref(),
                    &format!("{request_id}/save"),
                )?;
                let mut r = CommandResult::new("threshold.save", Status::Ok);
                r.request_id = Some(request_id);
                r.artifacts.push(saved.revision.to_hex());
                r.edits.push(EditReport {
                    step: "threshold.save".into(),
                    kind: "confidence_threshold".into(),
                    revision: saved.revision.to_hex(),
                    changed: saved.changed,
                    value: Some(saved.value.to_string()),
                    max: saved.max.map(|m| m.to_string()),
                });
                Ok(r)
            }
            Command::ImagesIngest { project, xmp_calibration, xmp_accuracy, request_id } => {
                // The values are checked before the project is opened: a refusal makes no edit.
                let given = xmp_calibration
                    .map(|t| ("xmp_calibration".to_string(), t))
                    .into_iter()
                    .chain(xmp_accuracy.map(|t| ("xmp_accuracy".to_string(), t)))
                    .collect();
                let params =
                    parallaxcraft_pipeline::info::C01.checked_params(given).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut key = project.as_os_str().as_encoded_bytes().to_vec();
                for (k, v) in &params {
                    key.extend_from_slice(format!("\n{k}={v}").as_bytes());
                }
                let hash = parallaxcraft_artifact::plain_hash(&key).to_hex();
                engine.accept_request(&request_id, "images.ingest", &hash)?;
                let job = engine.ingest(&request_id, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "images.ingest".into();
                Ok(r)
            }
            Command::ImagesQuality { project, request_id } => {
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let hash =
                    parallaxcraft_artifact::plain_hash(project.as_os_str().as_encoded_bytes()).to_hex();
                engine.accept_request(&request_id, "images.quality", &hash)?;
                let job = engine.image_quality(&request_id, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "images.quality".into();
                Ok(r)
            }
            Command::ImagesMatch {
                project,
                size,
                feature_limit,
                tie_point_limit,
                feature_limit_per_mpx,
                pair_selection,
                pairs_file,
                pair_neighbours,
                pair_loop,
                pair_budget,
                pair_rescue,
                pair_share_order,
                pair_share_position,
                pair_share_outside_window,
                guided_matching,
                stationary_filter,
                local_contrast,
                mask_keypoints,
                mask_tie_points,
                request_id,
            } => {
                use parallaxcraft_pipeline::workflow::{
                    FEATURE_LIMIT_PER_MPX, GUIDED_MATCHING, LOCAL_CONTRAST, MASK_KEYPOINTS, MASK_TIE_POINTS,
                    PAIR_BUDGET, PAIR_LOOP, PAIR_NEIGHBOURS, PAIR_RESCUE, PAIR_SELECTION, PAIR_SHARE_ORDER,
                    PAIR_SHARE_OUTSIDE_WINDOW, PAIR_SHARE_POSITION, PAIRS_FILE, STATIONARY_FILTER,
                };
                // The values are checked before the project is opened: a refusal makes no edit.
                let given = size
                    .map(|t| (parallaxcraft_pipeline::workflow::DETECTION_SIZE.to_string(), t))
                    .into_iter()
                    .chain(
                        feature_limit
                            .map(|t| (parallaxcraft_pipeline::workflow::FEATURE_LIMIT.to_string(), t)),
                    )
                    .chain(tie_point_limit.map(|n| {
                        (parallaxcraft_pipeline::workflow::TIE_POINT_LIMIT.to_string(), n.to_string())
                    }))
                    .chain(feature_limit_per_mpx.map(|n| (FEATURE_LIMIT_PER_MPX.to_string(), n.to_string())))
                    .chain(pair_selection.map(|t| (PAIR_SELECTION.to_string(), t)))
                    .chain(pairs_file.map(|p| (PAIRS_FILE.to_string(), p.to_string_lossy().into_owned())))
                    .chain(pair_neighbours.map(|n| (PAIR_NEIGHBOURS.to_string(), n.to_string())))
                    .chain(pair_loop.map(|t| (PAIR_LOOP.to_string(), t)))
                    .chain(pair_budget.map(|n| (PAIR_BUDGET.to_string(), n.to_string())))
                    .chain(pair_rescue.map(|n| (PAIR_RESCUE.to_string(), n.to_string())))
                    .chain(pair_share_order.map(|n| (PAIR_SHARE_ORDER.to_string(), n.to_string())))
                    .chain(pair_share_position.map(|n| (PAIR_SHARE_POSITION.to_string(), n.to_string())))
                    .chain(
                        pair_share_outside_window
                            .map(|n| (PAIR_SHARE_OUTSIDE_WINDOW.to_string(), n.to_string())),
                    )
                    .chain(guided_matching.map(|t| (GUIDED_MATCHING.to_string(), t.as_str().to_string())))
                    .chain(stationary_filter.map(|t| (STATIONARY_FILTER.to_string(), t.as_str().to_string())))
                    .chain(local_contrast.map(|t| (LOCAL_CONTRAST.to_string(), t.as_str().to_string())))
                    .chain(mask_keypoints.map(|t| (MASK_KEYPOINTS.to_string(), t.as_str().to_string())))
                    .chain(mask_tie_points.map(|t| (MASK_TIE_POINTS.to_string(), t.as_str().to_string())))
                    .collect();
                let params =
                    parallaxcraft_pipeline::info::C02.checked_params(given).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut key = project.as_os_str().as_encoded_bytes().to_vec();
                for (k, v) in &params {
                    key.extend_from_slice(format!("\n{k}={v}").as_bytes());
                }
                let hash = parallaxcraft_artifact::plain_hash(&key).to_hex();
                engine.accept_request(&request_id, "images.match", &hash)?;
                let job = engine.match_images(&request_id, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "images.match".into();
                Ok(r)
            }
            Command::ImagesOrient {
                project,
                terms,
                auto_terms,
                min_track_length,
                principal_point,
                focal_length,
                focal_length_prior,
                start,
                base,
                partition,
                submodel_size,
                global_adjustment,
                request_id,
            } => {
                use parallaxcraft_pipeline::info::{
                    AUTO_TERMS, BASE, FOCAL_LENGTH, FOCAL_LENGTH_PRIOR, GLOBAL_ADJUSTMENT, MIN_TRACK_LENGTH,
                    PARTITION, PRINCIPAL_POINT, START, SUBMODEL_SIZE, TERMS,
                };
                // The values are checked before the project is opened: a refusal makes no edit.
                let given = terms
                    .map(|t| (TERMS.to_string(), t))
                    .into_iter()
                    .chain(auto_terms.map(|t| (AUTO_TERMS.to_string(), t)))
                    .chain(min_track_length.map(|n| (MIN_TRACK_LENGTH.to_string(), n.to_string())))
                    .chain(principal_point.map(|p| (PRINCIPAL_POINT.to_string(), p)))
                    .chain(focal_length.map(|p| (FOCAL_LENGTH.to_string(), p)))
                    .chain(focal_length_prior.map(|p| (FOCAL_LENGTH_PRIOR.to_string(), p)))
                    .chain(start.map(|p| (START.to_string(), p)))
                    .chain(base.map(|p| (BASE.to_string(), p)))
                    .chain(partition.map(|p| (PARTITION.to_string(), p)))
                    .chain(submodel_size.map(|n| (SUBMODEL_SIZE.to_string(), n)))
                    .chain(global_adjustment.map(|g| (GLOBAL_ADJUSTMENT.to_string(), g)))
                    .collect();
                let params =
                    parallaxcraft_pipeline::info::C03.checked_params(given).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut key = project.as_os_str().as_encoded_bytes().to_vec();
                for (k, v) in &params {
                    key.extend_from_slice(format!("\n{k}={v}").as_bytes());
                }
                let hash = parallaxcraft_artifact::plain_hash(&key).to_hex();
                engine.accept_request(&request_id, "images.orient", &hash)?;
                let job = engine.orient_images(&request_id, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "images.orient".into();
                Ok(r)
            }
            Command::ModelFrameSet { project, component, box_points, up, expected_revision, request_id } => {
                let expected = parse_revision(expected_revision)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!(
                    "{}\ncomponent={component:?}\nbox_points={box_points:?}\nup={up:?}\nexpected={}",
                    project.display(),
                    expected.map(|e| e.to_hex()).unwrap_or_default()
                );
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "model_frame.set", &hash)?;
                let job = engine.set_model_frame(
                    &request_id,
                    component,
                    box_points,
                    up,
                    expected.as_ref(),
                    &control.cancel,
                )?;
                let mut r = engine.report(job);
                r.command = "model_frame.set".into();
                Ok(r)
            }
            Command::ModelFrameOrient {
                project,
                component,
                rotation,
                reset,
                expected_revision,
                request_id,
            } => {
                // The turn is checked before the project is opened: a refusal makes no edit.
                let turn = match (rotation.as_deref(), reset) {
                    (Some(text), false) => {
                        Some(parallaxcraft_commands::moves::parse_turn(text).map_err(EngineError::Refused)?)
                    }
                    (None, true) => None,
                    _ => return Err(EngineError::Refused("give a rotation or reset, one of the two".into())),
                };
                let expected = parse_revision(expected_revision)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!(
                    "{}\ncomponent={component:?}\nturn={turn:?}\nexpected={}",
                    project.display(),
                    expected.map(|e| e.to_hex()).unwrap_or_default()
                );
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "model_frame.orient", &hash)?;
                let saved = engine.save_model_orientation(
                    component,
                    turn,
                    expected.as_ref(),
                    &format!("{request_id}/model_orientation"),
                )?;
                let mut r = CommandResult::new("model_frame.orient", Status::Ok);
                r.request_id = Some(request_id);
                r.artifacts.push(saved.revision.to_hex());
                r.edits.push(EditReport {
                    step: "model_frame.orient".into(),
                    kind: "model_orientation".into(),
                    revision: saved.revision.to_hex(),
                    changed: saved.changed,
                    value: Some(format!("component {}", saved.component)),
                    max: None,
                });
                Ok(r)
            }
            Command::WorkVolumeSet {
                project,
                component,
                centre,
                extents,
                rotation,
                expected_revision,
                request_id,
            } => {
                // The numbers are checked before the project is opened: a refusal makes no edit.
                let numbers = frame::BoxNumbers {
                    centre: parse_numbers("centre", &centre)?,
                    extents: parse_numbers("extents", &extents)?,
                    rotation: match rotation.as_deref() {
                        Some(text) => parse_numbers("rotation", text)?,
                        None => [1.0, 0.0, 0.0, 0.0],
                    },
                };
                let expected = parse_revision(expected_revision)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!(
                    "{}\ncomponent={component}\n{numbers:?}\nexpected={}",
                    project.display(),
                    expected.map(|e| e.to_hex()).unwrap_or_default()
                );
                let hash = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "work_volume.set", &hash)?;
                let saved = engine.save_work_volume(
                    component,
                    numbers,
                    expected.as_ref(),
                    &format!("{request_id}/work_volume"),
                )?;
                let mut r = CommandResult::new("work_volume.set", Status::Ok);
                r.request_id = Some(request_id);
                r.artifacts.push(saved.revision.to_hex());
                r.edits.push(EditReport {
                    step: "work_volume.set".into(),
                    kind: "work_volume".into(),
                    revision: saved.revision.to_hex(),
                    changed: saved.changed,
                    value: Some(format!("component {}", saved.component)),
                    max: None,
                });
                Ok(r)
            }
            Command::DepthMapsBuild {
                project,
                size,
                filter,
                neighbours,
                method,
                passes,
                variant,
                masks,
                expected_revision,
                request_id,
            } => {
                use parallaxcraft_pipeline::stages::c05_depth::{
                    PARAM_FILTER, PARAM_MASKS, PARAM_METHOD, PARAM_NEIGHBOURS, PARAM_PASSES, PARAM_SIZE,
                    PARAM_VARIANT,
                };
                // The parameters are checked before the project is opened: a refusal makes no edit.
                let mut given = BTreeMap::new();
                if let Some(s) = size {
                    given.insert(PARAM_SIZE.to_string(), s);
                }
                if let Some(f) = filter {
                    given.insert(PARAM_FILTER.to_string(), f);
                }
                if let Some(n) = neighbours {
                    given.insert(PARAM_NEIGHBOURS.to_string(), n.to_string());
                }
                if let Some(m) = method {
                    given.insert(PARAM_METHOD.to_string(), m);
                }
                if let Some(n) = passes {
                    given.insert(PARAM_PASSES.to_string(), n.to_string());
                }
                if let Some(v) = variant {
                    given.insert(PARAM_VARIANT.to_string(), v);
                }
                if let Some(m) = masks {
                    given.insert(PARAM_MASKS.to_string(), m);
                }
                let params =
                    parallaxcraft_pipeline::info::C05.checked_params(given).map_err(EngineError::Refused)?;
                let expected = parse_revision(expected_revision)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut key = project.as_os_str().as_encoded_bytes().to_vec();
                for (k, v) in &params {
                    key.extend_from_slice(format!("\n{k}={v}").as_bytes());
                }
                let seen = expected.map(|e| e.to_hex()).unwrap_or_default();
                key.extend_from_slice(format!("\nexpected={seen}").as_bytes());
                let hash = parallaxcraft_artifact::plain_hash(&key).to_hex();
                engine.accept_request(&request_id, "depth_maps.build", &hash)?;
                let job = engine.build_depth_maps(&request_id, params, expected.as_ref(), &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "depth_maps.build".into();
                Ok(r)
            }
            Command::OrthomosaicMake {
                project,
                surface,
                pixel_size,
                long_side,
                region,
                fill,
                blend,
                seams,
                seam_scale,
                seam_stay,
                top_surface,
                projection,
                view,
                colour_enhancement,
                enhancement_contrast,
                enhancement_brightness,
                enhancement_shadows,
                enhancement_saturation,
                ghosting_filter,
                ghosting_size,
                ghosting_tolerance,
                ghosting_views,
                request_id,
            } => {
                // The parameters are checked before the project is opened: a refusal makes no edit.
                let surface = match surface.as_deref() {
                    None => None,
                    Some("full") => Some(false),
                    Some("decimated") => Some(true),
                    Some(other) => {
                        return Err(EngineError::Refused(format!(
                            "surface: {other:?} is not \"full\" or \"decimated\""
                        )));
                    }
                };
                use parallaxcraft_pipeline::info::{
                    BLEND, FILL, LONG_SIDE, PROJECTION, REGION, TOP_SURFACE, VIEW,
                };
                let mut given = BTreeMap::new();
                if let Some(t) = pixel_size {
                    given.insert(parallaxcraft_pipeline::workflow::PIXEL_SIZE.to_string(), t);
                }
                if let Some(n) = long_side {
                    given.insert(LONG_SIDE.to_string(), n.to_string());
                }
                if let Some(r) = region {
                    given.insert(REGION.to_string(), r);
                }
                if let Some(f) = fill {
                    given.insert(FILL.to_string(), f.to_string());
                }
                if let Some(b) = blend {
                    given.insert(BLEND.to_string(), b);
                }
                use parallaxcraft_pipeline::info::{SEAM_SCALE, SEAM_STAY, SEAMS};
                for (key, value) in [(SEAMS, seams), (SEAM_SCALE, seam_scale), (SEAM_STAY, seam_stay)] {
                    if let Some(v) = value {
                        given.insert(key.to_string(), v);
                    }
                }
                if let Some(t) = top_surface {
                    given.insert(TOP_SURFACE.to_string(), t);
                }
                if let Some(p) = projection {
                    given.insert(PROJECTION.to_string(), p);
                }
                if let Some(v) = view {
                    given.insert(VIEW.to_string(), v);
                }
                use parallaxcraft_pipeline::info::{
                    COLOUR_ENHANCEMENT, ENHANCEMENT_BRIGHTNESS, ENHANCEMENT_CONTRAST, ENHANCEMENT_SATURATION,
                    ENHANCEMENT_SHADOWS,
                };
                for (key, value) in [
                    (COLOUR_ENHANCEMENT, colour_enhancement),
                    (ENHANCEMENT_CONTRAST, enhancement_contrast),
                    (ENHANCEMENT_BRIGHTNESS, enhancement_brightness),
                    (ENHANCEMENT_SHADOWS, enhancement_shadows),
                    (ENHANCEMENT_SATURATION, enhancement_saturation),
                    (parallaxcraft_pipeline::info::GHOSTING_FILTER, ghosting_filter),
                    (parallaxcraft_pipeline::info::GHOSTING_SIZE, ghosting_size),
                    (parallaxcraft_pipeline::info::GHOSTING_TOLERANCE, ghosting_tolerance),
                    (parallaxcraft_pipeline::info::GHOSTING_VIEWS, ghosting_views),
                ] {
                    if let Some(v) = value {
                        given.insert(key.to_string(), v);
                    }
                }
                let params =
                    parallaxcraft_pipeline::info::C10.checked_params(given).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let mut key = project.as_os_str().as_encoded_bytes().to_vec();
                key.extend_from_slice(format!("\nsurface={surface:?}").as_bytes());
                for (k, v) in &params {
                    key.extend_from_slice(format!("\n{k}={v}").as_bytes());
                }
                let hash = parallaxcraft_artifact::plain_hash(&key).to_hex();
                engine.accept_request(&request_id, "orthomosaic.make", &hash)?;
                let job = engine.make_orthomosaic(&request_id, surface, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "orthomosaic.make".into();
                Ok(r)
            }
            Command::DenseCloudMake {
                project,
                depth,
                density,
                partial_input,
                colours,
                max_check_images,
                component,
                request_id,
            } => {
                let depth = depth
                    .map(|d| {
                        d.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("depth: {d:?} is not a product header"))
                        })
                    })
                    .transpose()?;
                let mut params = BTreeMap::new();
                if let Some(d) = density {
                    params.insert("density".to_string(), d.to_string());
                }
                params.insert("partial_input".to_string(), partial_input.to_string());
                if let Some(c) = colours {
                    params.insert("colours".to_string(), c);
                }
                if let Some(m) = max_check_images {
                    params.insert("max_check_images".to_string(), m);
                }
                if let Some(c) = component {
                    params.insert("component".to_string(), c.to_string());
                }
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = format!("{}\n{depth:?}\n{params:?}", project.display());
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "dense_cloud.make", &hash)?;
                let job = engine.dense_cloud(&request_id, depth, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "dense_cloud.make".into();
                Ok(r)
            }
            Command::PointsExport {
                project,
                cloud,
                output,
                replace,
                format,
                ply_encoding,
                normals,
                colours,
                confidence,
                shift,
                source,
                request_id,
            } => {
                let cloud = cloud
                    .map(|c| {
                        c.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("cloud: {c:?} is not a product header"))
                        })
                    })
                    .transpose()?;
                if !output.is_absolute() {
                    return Err(EngineError::Refused(format!(
                        "output: {} is not an absolute path",
                        output.display()
                    )));
                }
                let given = [
                    ("format", format),
                    ("ply_encoding", ply_encoding),
                    ("normals", normals),
                    ("colours", colours),
                    ("confidence", confidence),
                    ("shift", shift),
                    ("source", source),
                ];
                let params = given.into_iter().filter_map(|(k, v)| v.map(|v| (k.to_string(), v))).collect();
                // The parameters are checked before the project is opened: a refusal makes no edit.
                let params =
                    parallaxcraft_pipeline::info::C11.checked_params(params).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text =
                    format!("{}\n{cloud:?}\n{}\n{replace}\n{params:?}", project.display(), output.display());
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "points.export", &hash)?;
                let job =
                    engine.export_points(&request_id, cloud, params, output, replace, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "points.export".into();
                Ok(r)
            }
            Command::OrthomosaicExport {
                project,
                orthomosaic,
                output,
                replace,
                format,
                jpeg_quality,
                background,
                copy_long_side,
                tiff_compression,
                tiff_layout,
                bigtiff,
                world_file,
                request_id,
            } => {
                let orthomosaic = orthomosaic
                    .map(|o| {
                        o.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("orthomosaic: {o:?} is not a product header"))
                        })
                    })
                    .transpose()?;
                if !output.is_absolute() {
                    return Err(EngineError::Refused(format!(
                        "output: {} is not an absolute path",
                        output.display()
                    )));
                }
                let mut params = BTreeMap::new();
                params.extend(format.map(|v| ("format".to_string(), v)));
                params.extend(jpeg_quality.map(|v| ("jpeg_quality".to_string(), v.to_string())));
                params.extend(background.map(|v| ("background".to_string(), v)));
                params.extend(copy_long_side.map(|v| ("copy_long_side".to_string(), v.to_string())));
                params.extend(tiff_compression.map(|v| ("tiff_compression".to_string(), v)));
                params.extend(tiff_layout.map(|v| ("tiff_layout".to_string(), v)));
                params.extend(bigtiff.map(|v| ("bigtiff".to_string(), v)));
                params.extend(world_file.map(|v| ("world_file".to_string(), v)));
                // The parameters are checked before the project is opened: a refusal makes no edit.
                let params =
                    parallaxcraft_pipeline::info::C13.checked_params(params).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = format!(
                    "{}\n{orthomosaic:?}\n{}\n{replace}\n{params:?}",
                    project.display(),
                    output.display()
                );
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "orthomosaic.export", &hash)?;
                let job = engine.export_raster(
                    &request_id,
                    orthomosaic,
                    params,
                    output,
                    replace,
                    &control.cancel,
                )?;
                let mut r = engine.report(job);
                r.command = "orthomosaic.export".into();
                Ok(r)
            }
            Command::SurfaceExport {
                project,
                surface,
                output,
                replace,
                format,
                ply_encoding,
                gltf_scale,
                normals,
                colours,
                confidence,
                precision,
                shift,
                request_id,
            } => {
                let decimated = match surface.as_deref() {
                    None => None,
                    Some("full") => Some(false),
                    Some("decimated") => Some(true),
                    Some(other) => {
                        return Err(EngineError::Refused(format!(
                            "surface: {other:?} is not \"full\" or \"decimated\""
                        )));
                    }
                };
                if !output.is_absolute() {
                    return Err(EngineError::Refused(format!(
                        "output: {} is not an absolute path",
                        output.display()
                    )));
                }
                let mut params = BTreeMap::new();
                params.extend(format.map(|v| ("format".to_string(), v)));
                params.extend(ply_encoding.map(|v| ("ply_encoding".to_string(), v)));
                params.extend(gltf_scale.map(|v| ("gltf_scale".to_string(), v)));
                params.extend(normals.map(|v| ("normals".to_string(), v)));
                params.extend(colours.map(|v| ("colours".to_string(), v)));
                params.extend(confidence.map(|v| ("confidence".to_string(), v)));
                params.extend(precision.map(|v| ("precision".to_string(), v)));
                params.extend(shift.map(|v| ("shift".to_string(), v)));
                // The parameters are checked before the project is opened: a refusal makes no edit.
                let params = parallaxcraft_pipeline::info::C13S
                    .checked_params(params)
                    .map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = format!(
                    "{}\n{decimated:?}\n{}\n{replace}\n{params:?}",
                    project.display(),
                    output.display()
                );
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "surface.export", &hash)?;
                let job = engine.export_surface(
                    &request_id,
                    decimated,
                    params,
                    output,
                    replace,
                    &control.cancel,
                )?;
                let mut r = engine.report(job);
                r.command = "surface.export".into();
                Ok(r)
            }
            Command::SurfaceMake {
                project,
                depth,
                cloud,
                surface_type,
                cell_rule,
                cell_size,
                threshold,
                partial_input,
                colours,
                method,
                detail_tolerance,
                specks,
                component,
                request_id,
            } => {
                let depth = depth
                    .map(|d| {
                        d.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("depth: {d:?} is not a product header"))
                        })
                    })
                    .transpose()?;
                let mut params = BTreeMap::new();
                if let Some(t) = threshold {
                    params.insert("threshold".to_string(), t.to_string());
                }
                params.insert("partial_input".to_string(), partial_input.to_string());
                if let Some(c) = colours {
                    params.insert("colours".to_string(), c);
                }
                if let Some(m) = method {
                    params.insert("method".to_string(), m);
                }
                if let Some(t) = detail_tolerance {
                    params.insert("detail_tolerance".to_string(), t);
                }
                if let Some(s) = specks {
                    params.insert("specks".to_string(), s);
                }
                if let Some(c) = component {
                    params.insert("component".to_string(), c.to_string());
                }
                for (key, value) in
                    [("surface_type", surface_type), ("cell_rule", cell_rule), ("cell_size", cell_size)]
                {
                    if let Some(v) = value {
                        params.insert(key.to_string(), v);
                    }
                }
                let cloud = cloud
                    .map(|c| {
                        c.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("cloud: {c:?} is not a product header"))
                        })
                    })
                    .transpose()?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = format!("{}\n{depth:?}\n{cloud:?}\n{params:?}", project.display());
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "surface.make", &hash)?;
                let job = engine.surface(&request_id, depth, cloud, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "surface.make".into();
                Ok(r)
            }
            Command::SurfaceDecimate { project, surface, budget, method, request_id } => {
                // The budget and the method are checked before the project is opened: a refusal
                // makes no edit.
                let surface = surface
                    .map(|s| {
                        s.parse::<ContentHash>().map_err(|_| {
                            EngineError::Refused(format!("surface: {s:?} is not a product header"))
                        })
                    })
                    .transpose()?;
                let mut params = BTreeMap::from([("budget".to_string(), budget.to_string())]);
                if let Some(m) = method {
                    params.insert("method".to_string(), m);
                }
                let params =
                    parallaxcraft_pipeline::info::C09.checked_params(params).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = format!("{}\n{surface:?}\n{params:?}", project.display());
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "surface.decimate", &hash)?;
                let job = engine.decimate(&request_id, surface, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "surface.decimate".into();
                let count = |k: &str| r.counts.get(&format!("decimate.{k}")).copied();
                if let (Some(source), Some(faces)) = (count("source_faces"), count("faces"))
                    && source == faces
                {
                    r.reasons.push(format!(
                        "decimate: no reduction was necessary: the surface has {faces} faces, at most the budget {budget}; it is given back unchanged"
                    ));
                }
                Ok(r)
            }
            Command::CamerasExport {
                project,
                output,
                replace,
                mode,
                names,
                image_root,
                tie_points,
                shift,
                component,
                settings,
                request_id,
            } => {
                if !output.is_absolute() || output.starts_with(&project) {
                    return Err(EngineError::Refused(format!(
                        "output: {} is not an absolute path outside the project",
                        output.display()
                    )));
                }
                let image_root = image_root
                    .map(|root| {
                        root.to_str()
                            .map(str::to_string)
                            .ok_or_else(|| EngineError::Refused("image_root: not a UTF-8 path".into()))
                    })
                    .transpose()?;
                let given = [
                    ("mode", mode),
                    ("names", names),
                    ("image_root", image_root),
                    ("tie_points", tie_points),
                    ("shift", shift),
                    ("component", component.map(|c| c.to_string())),
                ];
                if let Some(k) = settings.keys().find(|k| given.iter().any(|(g, _)| g == k)) {
                    return Err(EngineError::Refused(format!("settings: {k} is a field of the command")));
                }
                let params = given
                    .into_iter()
                    .filter_map(|(k, v)| v.map(|v| (k.to_string(), v)))
                    .chain(settings)
                    .collect();
                // The parameters are checked before the project is opened: a refusal makes no edit.
                let params =
                    parallaxcraft_pipeline::info::C12.checked_params(params).map_err(EngineError::Refused)?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let text = format!("{}\n{}\n{replace}\n{params:?}", project.display(), output.display());
                let hash = parallaxcraft_artifact::plain_hash(text.as_bytes()).to_hex();
                engine.accept_request(&request_id, "cameras.export", &hash)?;
                let job = engine.export_cameras(&request_id, output, replace, params, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "cameras.export".into();
                Ok(r)
            }
            Command::JobStatus { project, job } => {
                let engine = Engine::open(&project, OpenMode::ReadOnly, &node, self.execution.clone())?;
                Ok(engine.report(engine.job_of(&job)?))
            }
            Command::JobCancel { project, job } => {
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let job = engine.job_of(&job)?;
                engine.cancel_job(job)?;
                let mut r = engine.report(job);
                r.command = "job.cancel".into();
                Ok(r)
            }
            Command::ProductsMakeCurrent { project, product, expected_revision, component, request_id } => {
                // The ids are checked before the project is opened: a refusal makes no edit.
                let hash = |text: &str, what: &str| {
                    text.parse::<ContentHash>()
                        .map_err(|_| EngineError::Refused(format!("{what}: {text:?} is not an artifact id")))
                };
                let (header, expected) =
                    (hash(&product, "product")?, hash(&expected_revision, "expected_revision")?);
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let key = format!("{header}/{expected}/{component:?}");
                let digest = parallaxcraft_artifact::plain_hash(key.as_bytes()).to_hex();
                engine.accept_request(&request_id, "products.make_current", &digest)?;
                let made =
                    engine.make_current(&header, component, &expected, &format!("{request_id}/current"))?;
                let mut r = CommandResult::new("products.make_current", Status::Ok);
                r.request_id = Some(request_id);
                r.artifacts.push(made.revision.to_hex());
                r.edits.push(EditReport {
                    step: "products.make_current".into(),
                    kind: "current_product".into(),
                    revision: made.revision.to_hex(),
                    changed: true,
                    value: Some(format!("{} {header}", made.kind)),
                    max: None,
                });
                Ok(r)
            }
            Command::ProductsPin { project, product, unpin } => {
                let hash = product.parse::<ContentHash>().map_err(|_| {
                    EngineError::Refused(format!("product: {product:?} is not an artifact id"))
                })?;
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                engine.pin(hash, !unpin)?;
                let mut r = CommandResult::new("products.pin", Status::Ok);
                r.artifacts = engine.pins().iter().map(ContentHash::to_hex).collect();
                Ok(r)
            }
            Command::ProjectClean { project, grace, dry_run } => {
                let grace = grace
                    .as_deref()
                    .map(clean::parse_grace)
                    .transpose()
                    .map_err(EngineError::Refused)?
                    .unwrap_or(parallaxcraft_coord::cleanup::GRACE);
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let cleaned = engine.clean(grace, dry_run)?;
                let mut r = CommandResult::new("project.clean", Status::Ok);
                let scan = &cleaned.scan;
                for (name, n) in [
                    ("clean.removable", scan.removable.len() as u64),
                    ("clean.removable_bytes", scan.bytes),
                    ("clean.removed", cleaned.removed),
                    ("clean.freed_bytes", cleaned.freed),
                    ("clean.waiting", scan.waiting),
                    ("clean.waiting_bytes", scan.waiting_bytes),
                    ("clean.kept", scan.kept),
                ] {
                    r.counts.insert(name.into(), n);
                }
                if let Some(why) = &scan.blocked {
                    r.reasons.push(format!("nothing was removed: {why}"));
                }
                Ok(r)
            }
            Command::JobPause { project, job } => {
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let job = engine.job_of(&job)?;
                engine.coord.pause(job)?;
                let mut r = engine.report(job);
                r.command = "job.pause".into();
                Ok(r)
            }
            Command::JobResume { project, job } => {
                let mut engine = open_write(&project, &node, &self.execution, control)?;
                let job = engine.job_of(&job)?;
                control::refuse_unpaused(&engine, job)?;
                // The rights that the job keeps must come back first; else it stays paused.
                if let Err(why) = engine.restore_rights(job)? {
                    let mut r = engine.report(job);
                    r.command = "job.resume".into();
                    r.reasons.push(format!("the job stays paused: {why}"));
                    return Ok(r);
                }
                engine.resume_job(job)?;
                engine.run_job(job, &control.cancel)?;
                let mut r = engine.report(job);
                r.command = "job.resume".into();
                Ok(r)
            }
        }
    }

    /// Executes a command under a job control: another thread pauses or cancels its job
    /// through `control` and reads its progress there.
    pub fn execute_with(&mut self, command: Command, control: &Arc<JobControl>) -> CommandResult {
        self.execute_kept(command, control, None)
    }

    /// Executes a command of a client with limited rights under a job control: a job that it
    /// makes keeps `kept` (`None`: the rights of the user).
    pub fn execute_kept(
        &mut self,
        command: Command,
        control: &Arc<JobControl>,
        kept: Option<&JobRights>,
    ) -> CommandResult {
        let name = command.id();
        self.run(command, control, kept).unwrap_or_else(|e| error_result(name, e))
    }
}

/// An estimate's dry run of a command: where its estimate goes, and the temporary folder of a
/// project that its pipeline file makes.
pub(crate) struct DryRun {
    pub slot: DrySlot,
    pub folder: PathBuf,
}

impl InProcessClient {
    /// The estimate of a job command (`estimate`; plans/fv/jobs.md §4.12): the command runs
    /// dry with the code of its run, and its job is planned, not run. The project is not
    /// changed; a new project is planned in a temporary folder, which goes after.
    fn estimate(&mut self, command: Command) -> QueryResult {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let folder = std::env::temp_dir().join(format!("parallaxcraft-estimate-{}-{n}", std::process::id()));
        let made = std::fs::create_dir_all(&folder);
        let dry = DryRun { slot: DrySlot::default(), folder: folder.clone() };
        let answer = match made {
            Err(e) => {
                Err(EngineError::Refused(format!("the folder of the estimate {}: {e}", folder.display())))
            }
            Ok(()) => self.run_maybe_dry(command, &JobControl::new(), None, Some(&dry)),
        };
        let _ = std::fs::remove_dir_all(&folder);
        let estimate = dry.slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        estimate_result("estimate", answer, estimate)
    }

    /// What the next run of a job's request runs again (`job.again`): the request of the job,
    /// under a new request id, planned dry on the current head as [`Self::estimate`] plans.
    fn again(&mut self, project: &Path, job: &str) -> QueryResult {
        let slot = DrySlot::default();
        let answer = (|| {
            let mut engine = Engine::open_dry(project, &self.node, self.execution.clone(), slot.clone())?;
            let earlier = engine.job_of(job)?;
            let (mut request, _) =
                rights::parse_request(&String::from_utf8_lossy(&engine.coord.request(earlier)?))
                    .map_err(|e| EngineError::Refused(format!("the request of job {earlier}: {e}")))?;
            request.request_id = format!("{}#again", request.request_id);
            engine.again = Some(earlier);
            let policy = engine.coord.head(earlier).map(|j| j.policy).unwrap_or(FailurePolicy::Stop);
            let new = engine.start_job(&request, policy)?;
            engine.run_job(new, &AtomicBool::new(false))?;
            let mut r = engine.report(new);
            r.command = "job.again".into();
            Ok(r)
        })();
        let estimate = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        estimate_result("job.again", answer, estimate)
    }
}

/// The answer of an estimate: the estimate of the job its command planned; a refusal of the
/// command is the estimate's, with its reasons.
fn estimate_result(
    name: &str,
    answer: Result<CommandResult, EngineError>,
    estimate: Option<parallaxcraft_commands::estimate::EstimateReport>,
) -> QueryResult {
    match (answer, estimate) {
        (Err(e), _) => {
            let r = error_result(name, e);
            QueryResult::refused(name, r.status, r.reasons.join("; "))
        }
        (Ok(r), None) if r.status != Status::Ok => QueryResult::refused(name, r.status, r.reasons.join("; ")),
        (Ok(_), None) => {
            QueryResult::refused(name, Status::Refused, "the command makes no job: nothing to estimate")
        }
        (Ok(r), Some(estimate)) => {
            let mut q = QueryResult::new(name, Status::Ok);
            q.reasons = r.warnings;
            q.estimate = Some(Box::new(estimate));
            q
        }
    }
}

impl EngineClient for InProcessClient {
    fn execute(&mut self, command: Command) -> CommandResult {
        self.execute_with(command, &JobControl::new())
    }

    fn query(&mut self, query: Query) -> QueryResult {
        match query {
            Query::ImagesList { .. }
            | Query::ImagesSensors { .. }
            | Query::ImagesFiles { .. }
            | Query::ImagesThumbnail { .. }
            | Query::OrthomosaicRegion { .. }
            | Query::ProductsList { .. } => browse::answer(&self.node, &self.execution, query),
            Query::SurfaceMesh { .. } => surface_view::answer(&self.node, query),
            Query::SurfaceTiles { .. } => surface_tiles::answer(&self.node, query),
            Query::OrientationPoints { .. } => orientation_view::answer(&self.node, query),
            Query::OrientationReview { .. }
            | Query::OrientationCameras { .. }
            | Query::OrientationQuality { .. } => review::answer(&self.node, query),
            Query::WorkVolumeShow { project, component } => {
                frame::answer(&self.node, &self.execution, &project, component)
            }
            Query::Estimate { command } => self.estimate(*command),
            Query::JobAgain { project, job } => self.again(&project, &job),
            Query::Doctor { project, bundle } => {
                match doctor::report(&self.execution, project.as_deref(), bundle.as_deref()) {
                    Ok(report) => {
                        let mut q = QueryResult::new("doctor", Status::Ok);
                        q.doctor = Some(Box::new(report));
                        q
                    }
                    Err(e) => QueryResult::refused("doctor", Status::Failed, e),
                }
            }
            _ => cloud::answer(&self.node, query),
        }
    }
}

/// The folder of a pipeline file (relative paths in it are relative to this folder).
pub fn base_folder(file: &Path) -> PathBuf {
    let absolute = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
    absolute.parent().map(Path::to_path_buf).unwrap_or_default()
}

/// The revision text of a command (`expected_revision`), checked before the project is opened.
fn parse_revision(text: Option<String>) -> Result<Option<ContentHash>, EngineError> {
    text.map(|text| {
        text.parse::<ContentHash>()
            .map_err(|_| EngineError::Refused(format!("expected_revision: {text:?} is not a revision")))
    })
    .transpose()
}

/// `N` finite numbers separated by commas.
fn parse_numbers<const N: usize>(name: &str, text: &str) -> Result<[f64; N], EngineError> {
    let words: Vec<&str> = text.split(',').map(str::trim).collect();
    let values: Option<Vec<f64>> =
        words.iter().map(|w| w.parse::<f64>().ok().filter(|v| v.is_finite())).collect();
    values
        .and_then(|v| <[f64; N]>::try_from(v).ok())
        .ok_or_else(|| EngineError::Refused(format!("{name}: {N} numbers separated by commas, not {text:?}")))
}
