#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The coordinator of one workstation (plans/fv/platform.md §3.3 row `parallaxcraft-coord`;
//! plans/fv/jobs.md §4.2, §4.6), inside the host. It does no heavy computation.
//!
//! - Its state is rebuilt from the accepted records of the project folder ([`Coordinator::load`]):
//!   the project folder is the authority, never a local index. Recovery records the decisions
//!   that the ledger requires and that a stop left out, the stage ends that a durable head
//!   already decided, and a `lost` observation for each attempt of a gone worker.
//! - Every record goes through the project sequencer and is applied only once it is durable;
//!   nothing is confirmed (grant, answer, publication) before its record.
//! - [`Coordinator::run`]: plans stages through the injected [`Planner`], grants tasks to the
//!   injected [`Executor`], accepts at most one commit per logical task, and runs the product
//!   commit protocol (§4.6 "Product commit protocol", "A state result", "Export publication").
//!   The long checks (`Planner::assemble`) run before the sequenced step, which checks the job
//!   state again: a cancel is ordered against the publication record.
//! - [`export`]: export publication to user paths, with replacement, backup, and recovery of
//!   open intents (resolved on load before anything goes on).
//! - Stage reuse (plans/fv/jobs.md §4.3): before the first plan round of a stage, the stage key
//!   of the planner is looked up among the published results of every job; a candidate whose
//!   payloads pass their checks becomes a `reuse` record, and the stage publishes that result
//!   again for this job by the normal protocol (an export publishes its files again). A miss
//!   plans the stage, with the key on its first plan record.
//! - Completion records ([`cache`]): one in `cache/` for each committed task; a commit of a key
//!   whose binding was retired is a repair record.
//! - Checked cache hits and repairs ([`repair`]): the task lookup over variants before the
//!   first attempt, the quarantine of confirmed damaged bytes (`cleanup/`), the retirement of
//!   unavailable bindings, the commit step that looks the key up again, and the repair of a
//!   lost input of a task of the job.
//! - Clean-up ([`cleanup`]): pins, the mark, the grace period, sequenced delete batches, and
//!   the early release of layers.

pub mod cache;
pub mod cleanup;
mod export;
mod kept;
mod named;
mod repair;
pub mod speed;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use cleanup::{Cleaned, CleanupRecord, CleanupScan, GraceClock};
use export::Exported;
pub use export::{
    ExportEntry, ExportIntent, ExportOp, ExportOutcome, ExportRecord, Exports, ObjectId, OldOutput,
};
use kept::Kept;
pub use kept::{JobHead, MeasureSizes, Sizes, StageHead};
use parallaxcraft_jobs::{
    Assignment, AttemptEnd, AttemptId, BlockReason, Executor, FailurePolicy, JobId, JobRecord, JobState,
    JobStatus, PassTimes, PauseReason, RecordPart, Report, StageOutcome, StageSpec, TaskId, TaskSpec, Waited,
};
use parallaxcraft_project::revision::{ProductEntry, StateEntry};
use parallaxcraft_project::{HeadRecord, JobPart, Project, ProjectError, RecordGroup, Stream, layout};
use parallaxcraft_types::{ContentHash, DeclaredStorage, Resources};
pub use repair::Quarantine;
use serde::{Deserialize, Serialize};

/// How long the coordinator waits before it looks again when ready work waits only for
/// resources that other processes of the workstation hold.
const RESOURCE_POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// How long ready work waits for the resources of other processes before the run says so, and
/// how often it says so again while it waits (a held reservation is never a silent stall).
const WAIT_WARN: std::time::Duration = std::time::Duration::from_secs(10);
const WAIT_WARN_AGAIN: std::time::Duration = std::time::Duration::from_secs(60);

/// How long ready tasks wait with no free slot of their class before the job's progress says
/// what they wait for (plans/fv/jobs.md §4.7 "Waiting is shown"; a fixed Proposal value, not a
/// setting).
pub const WAIT_SHOWN: std::time::Duration = std::time::Duration::from_secs(30);

/// How long ready work waits, with nothing of its job running and no reservation of another
/// process to wait for, for memory that other programs (or this app's own process) use, before
/// the job pauses with the shortfall (pxc-7x6w; plans/fv/jobs.md §4.7, §4.12: a ready task never
/// waits for ever). Such memory may never come back: a gopro-415 C6 waited 2 h on an 8 GiB node
/// for the coordinator's own memory, a phone-42 C6 56 h on a 48 GB Mac beside a browser. A paused
/// job continues when a person asks, after closing programs or with a larger budget. A fixed
/// Proposal value, not a setting.
pub const MEMORY_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// The part of [`MEMORY_WAIT_LIMIT`] after which a waiting task whose kind splits is cut to the
/// memory that is free now (pxc-g952s): one minute, so a short rise of another program's memory
/// cuts nothing.
const MEMORY_SPLIT_SHARE: u32 = 15;

/// The longest hold of the grants after a refused one ([`Refused`]).
const REFUSED_HOLD_MAX: std::time::Duration = std::time::Duration::from_secs(3);

/// The worker refused the last grants (`no_fit`) with no other end since: the grants are held for
/// a moment, twice as long each time, so a worker whose admission sees less than what it reported
/// free gets no stream of durable grants and refusals (pxc-g952s: the likely cause of a run that
/// wrote 40 files a second for 30 minutes with its runners idle).
#[derive(Clone, Debug)]
struct Refused {
    times: u32,
    until: std::time::Instant,
    detail: String,
}

/// The most ends that one pass of a run settles together (one record file of their ends).
const MAX_END_BATCH: usize = 256;

/// How often a run looks for a cancel or a pause while attempts run: a control command answers
/// when its record is durable, never only at the end of a task (app subplan §2.8 W8).
const CONTROL_POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// How often the observer sees a job whose records do not change (one long task).
const OBSERVE_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

/// How often a run whose attempts commit tells the checkpoint what it measured, beside the stage
/// ends, pauses and memory ends: what a run cut in a long stage loses at most.
const CHECKPOINT_EVERY: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// A coordinator failure: the project or a record. Nothing after it was confirmed.
#[derive(Debug, thiserror::Error)]
pub enum CoordError {
    #[error(transparent)]
    Project(#[from] ProjectError),
    #[error(transparent)]
    State(#[from] parallaxcraft_jobs::StateError),
    #[error("record: {0}")]
    Record(String),
    #[error("no job {0}")]
    NoJob(JobId),
    /// A test stop at a durable step ([`Coordinator::set_stops`]): the process "ends" here.
    #[error("stopped before {0}")]
    Stopped(String),
}

/// A test hook that is asked before each durable step of the coordinator, with the step's
/// label; `true` stops the coordinator there, as a process stop would (the crash-point walks
/// of plans/fv/jobs.md §4.6 "Tests").
pub type Stops = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// The checked result of a stage, from the planner.
#[derive(Clone, Debug, PartialEq)]
pub enum StageResult {
    /// A product: its header container (already in the store).
    Product { kind: String, header: ContentHash, partial: bool, limits: Vec<String> },
    /// A project-state result.
    State { kind: String, value: ContentHash },
    /// The checked files of an export for a user path, with their hashes, which the tasks wrote at
    /// the staging name of the step's export intent: one file with an empty name is the
    /// destination itself; else the files of an output folder at the destination. `limits`: the
    /// limits of a partial input; the stage then ends `partial` after the publication, never `ok`.
    Export { files: Vec<(String, ContentHash)>, limits: Vec<String> },
    /// A valid end with no valid result.
    NoValidSolution { reason: String },
}

/// A stage that cannot plan or assemble.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanFailure {
    /// Bytes it needs cannot be read: the job pauses (storage rules).
    Unavailable(String),
    /// The stage cannot use its input: a terminal end of the stage.
    Invalid(String),
    /// A unit of its work does not fit the node's budget even at its smallest: the job pauses
    /// with the shortfall before any grant of the stage (plans/fv/jobs.md §4.12 "Preflight").
    Shortfall(String),
}

/// A published stage result offered to [`Planner::reuse`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// The product header or the state value (an export is never reused: its files are not in
    /// the store, and a repeat writes them again).
    pub result: ContentHash,
}

/// A stage result that passed the checks of a reuse.
#[derive(Clone, Debug, PartialEq)]
pub struct Reusable {
    /// The result to publish for this job.
    pub result: StageResult,
    /// The payloads that were checked.
    pub payloads: Vec<ContentHash>,
}

/// The outcome of the checks of a reuse candidate.
#[derive(Clone, Debug, PartialEq)]
pub enum Reuse {
    /// Every check passed.
    Hit(Reusable),
    /// A miss: a result or payload is absent or damaged, or the result is not this stage's.
    /// `damaged`: the names whose bytes the checks confirmed damaged; the host quarantines
    /// them, so the stage can publish its new result under the same names.
    Miss { damaged: Vec<ContentHash> },
}

/// The stage logic that the engine supplies.
pub trait Planner {
    /// One planning round of a stage: the new tasks, and whether planning is complete. `items`
    /// is the item index of the project ([`cache::Bindings::item_reusable`]): a hint for which
    /// items have a committed result that the job may bind (plans/fv/jobs.md §4.3 "Item keys
    /// inside batches"); the lookup before each first attempt decides.
    fn plan(
        &self,
        job: &JobState,
        stage: &StageSpec,
        items: &cache::Bindings,
    ) -> Result<(Vec<TaskSpec>, bool), PlanFailure>;
    /// The checked result of a stage whose tasks have their ends.
    fn assemble(&self, job: &JobState, stage: &StageSpec) -> Result<StageResult, PlanFailure>;
    /// The destination of an export step and whether the user allows its replacement; `None` for
    /// any other stage. The host opens the export operation before the step's first task.
    fn export_output(&self, _job: &JobState, _stage: &StageSpec) -> Option<(PathBuf, bool)> {
        None
    }
    /// The stage key ([`cache::stage_key`]) of a stage whose inputs are bound; `None` for a
    /// stage that is never reused (ingest lists and reads its sources again).
    /// The bytes the layers of a planned stage write to the project store, when the stage
    /// declares them (plans/fv/jobs.md §4.12 "Preflight"; the dense stages).
    fn storage(&self, _job: &JobState, _stage: &StageSpec) -> Option<DeclaredStorage> {
        None
    }
    /// The memory the smallest task of a stage not yet planned needs on any node, when its
    /// package declares it (plans/fv/jobs.md §4.12 "Preflight"; [`JobState::memory_preflight`]).
    fn least_memory(&self, _job: &JobState, _stage: &StageSpec) -> Option<u64> {
        None
    }
    /// The parts of `task`, a task of `stage` whose kind splits ([`TaskSpec::splits`]), for a
    /// node with the budget `full` (pxc-8rsu): task specs of the stage, in order, that together
    /// give what its readers take from it, which [`JobState::split`] puts in its place. `None`: the
    /// task is its kind's smallest unit; the job pauses with the shortfall.
    fn split(
        &self,
        _job: &JobState,
        _stage: &StageSpec,
        _task: &TaskSpec,
        _full: &Resources,
    ) -> Option<Vec<TaskSpec>> {
        None
    }
    fn stage_key(&self, _job: &JobState, _stage: &StageSpec) -> Result<Option<ContentHash>, PlanFailure> {
        Ok(None)
    }
    /// Checks a published stage result as a reuse candidate for `stage` (plans/fv/jobs.md §4.5,
    /// rule 5, on the result and every payload it needs) and gives the result that this job
    /// publishes. A miss: a payload is absent or damaged, or the result cannot be read as this
    /// stage's (`PlanFailure::Invalid` is a miss too). `PlanFailure::Unavailable` is a check
    /// that could not finish: not a miss; the job pauses by the storage rules.
    fn reuse(
        &self,
        _job: &JobState,
        _stage: &StageSpec,
        _candidate: &Candidate,
    ) -> Result<Reuse, PlanFailure> {
        Ok(Reuse::Miss { damaged: vec![] })
    }
}

/// Where a plan round can give out its tasks in its own durable step ([`Coordinator::run`]).
struct Granting<'a> {
    node: &'a str,
    executor: &'a dyn Executor,
    in_flight: &'a mut Vec<AttemptId>,
}

/// What the lookup before the first plan round of a stage found.
enum Lookup {
    /// A `reuse` record is durable.
    Reused,
    /// No candidate passed: plan the stage, with its key.
    Miss(Option<ContentHash>),
    /// The stage ended or the job paused.
    Stopped,
}

/// The publication decision of a head record (the `decision` table).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub job: JobId,
    pub stage: String,
    /// The commit id: one occurrence of a stage in a job.
    pub commit: String,
    /// The published header or state value.
    pub result: ContentHash,
    /// The persistent product id, for a product.
    #[serde(default)]
    pub product_id: Option<String>,
    /// The result is current in the new revision (else kept, not current, or job result only).
    pub current: bool,
}

/// The coordinator.
pub struct Coordinator {
    project: Arc<Project>,
    /// The job that runs and the newest one whole, every other one resting ([`kept`]).
    jobs: BTreeMap<JobId, Kept>,
    /// The sizes that a resting job keeps.
    measure: MeasureSizes,
    /// The export operations (`exports/`).
    exports: Exports,
    /// The records of `cache/`, in the project order.
    cache: Vec<cache::CacheRecord>,
    /// The bindings that these records give.
    bindings: cache::Bindings,
    /// The quarantine decisions of `cleanup/`, in the project order.
    quarantines: Vec<Quarantine>,
    /// The pins and delete batches of `cleanup/`, and this process's grace clock.
    cleanup: cleanup::CleanupState,
    /// The tasks this process has looked up: one task lookup per task and process (a binding
    /// made after it is found by the commit step).
    looked: BTreeMap<JobId, std::collections::BTreeSet<TaskId>>,
    /// Checked cache hits of a lookup round that need no decision, not yet durable: written as
    /// one step with the next records (pxc-y4hr: one durable step for each of thousands of hits
    /// made a resumed stage replay its cache at a few hits a second).
    hits: Vec<JobRecord>,
    /// What the guesses about released layers found in this lookup round.
    guessed: Option<named::Guessed>,
    /// The times of the stages run in this process (a run report, [`speed`]).
    timings: speed::Timings,
    /// Record batches written by this coordinator (progress of a run pass).
    written: u64,
    stops: Option<Stops>,
    /// Set by a front end: the run pauses its job (a user pause).
    pause_request: Option<Arc<AtomicBool>>,
    /// The GPU device of the runs, recorded in the grants of GPU variants.
    gpu_device: Option<String>,
    /// Told the state of a job after each durable batch of its records, with the batch count.
    observer: Option<Observer>,
    /// What each running job waits for, as its progress shows it ([`WAIT_SHOWN`]).
    waiting: BTreeMap<JobId, String>,
    /// The progress notices that came with no durable batch (a wait shown or cleared): the
    /// order of the snapshots is `written + notices`.
    notices: u64,
    /// [`WAIT_SHOWN`], shorter in tests.
    wait_shown_after: std::time::Duration,
    /// [`MEMORY_WAIT_LIMIT`], shorter in tests.
    memory_wait_limit: std::time::Duration,
    /// The grants that the worker refused since the last other end ([`Refused`]).
    refused: Option<Refused>,
    /// The measured time of a task on a variant, for the speed rule
    /// ([`JobState::cpu_instead`]); `None`: no CPU variant runs in place of a busy GPU (a
    /// deterministic job, D24, keeps its GPU profile).
    speed_rule: Option<SpeedRule>,
    /// Whether the CPU may take a GPU step's task in place of a busy GPU (the node setting
    /// `parallaxcraft_gpu::setting::cpu_in_gpu_steps`; D34.1); off: the speed rule still holds
    /// room for a waiting task, but no CPU variant runs for a busy GPU.
    cpu_in_gpu_steps: bool,
    /// When each attempt in flight was given to the executor: how long it has run, for the room
    /// a grant pass holds ([`JobState::grant_pass`]).
    started: std::sync::Mutex<BTreeMap<(JobId, AttemptId), std::time::Instant>>,
    /// The highest job id that the document's records name (cache, heads, exports): a new job
    /// id is above it, also when `run/jobs/` was deleted.
    job_floor: u64,
    /// The free bytes of the project store's file system, for the storage check before the
    /// first grant of a plan generation ([`JobState::storage_shortfall`]); `None`: no check.
    free_space: Option<FreeSpace>,
    /// The storage each stage declared, by job, step, plan generation and round (asked once).
    declared: DeclaredLayers,
    /// Told what a running job measured so far, when a stage of it ends, it pauses, or an
    /// attempt of it ended for memory ([`Coordinator::set_checkpoint`]).
    checkpoint: Option<Checkpoint>,
    /// An attempt ended for memory since the last checkpoint.
    checkpoint_due: bool,
    /// When the last checkpoint was told, and whether a committed attempt measured its use since
    /// then: a stage of thousands of seconds tells it every [`CHECKPOINT_EVERY`] too.
    checkpoint_at: std::time::Instant,
    measured_since: bool,
    /// A plan with no write runs ([`Coordinator::plan_only`]): an export step opens no operation.
    planning_only: bool,
    /// The staging paths that the export steps of a plan with no write would have.
    dry_staging: BTreeMap<(JobId, String), PathBuf>,
}

/// A keeper of what a run measured: the job's state and the measured use of its task classes
/// ([`speed::KindUse`]), at the points that a cut run would lose (pxc-82zw).
pub type Checkpoint = Box<dyn FnMut(&JobState, &BTreeMap<String, speed::KindUse>) + Send>;

/// The free bytes of the file system of the project store, read when asked; `None`: not known.
pub type FreeSpace = Box<dyn Fn() -> Option<u64> + Send>;

/// The declared layers of a stage by job, stage, plan generation and planned task count (a later
/// plan round declares again: the surface's blocks once its plan has ended).
type DeclaredLayers = BTreeMap<(JobId, String, u32, usize), Option<DeclaredStorage>>;

/// A measure of a task on one of its variants.
type Measure<T> = Box<dyn Fn(&TaskSpec, u32) -> Option<T> + Send>;

/// The measured times of the speed rule ([`JobState::cpu_instead`]).
pub struct SpeedRule {
    /// The time in ms of a task on one of its variants, start and transfers in it; `None`: not
    /// measured.
    pub ms: Measure<f64>,
    /// The device use of a task on a GPU variant ([`parallaxcraft_jobs::DeviceTime`]); `None`:
    /// not measured.
    pub device: Measure<parallaxcraft_jobs::DeviceTime>,
}

impl std::fmt::Debug for SpeedRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpeedRule")
    }
}

/// A watcher of job progress: the state after each durable batch or progress notice, the order
/// of the notice in this epoch, and what the job waits for when that is shown.
pub type Observer = Box<dyn FnMut(&JobState, u64, Option<&str>) + Send>;

impl std::fmt::Debug for Coordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Coordinator")
            .field("project", &self.project.path())
            .field("jobs", &self.jobs.len())
            .field("written", &self.written)
            .finish()
    }
}

/// The scheduler's choice in one pass, as a counter sample of the run's trace (pxc-srrt; nothing
/// while no trace is written): the job's attempts in flight with the pass's grants, the slots and
/// the resources free before it (`free`: the node's budget less every reservation of the
/// workstation; absent with no budget), and the ready tasks it left waiting, by what each lacks
/// ([`JobState::ready_left`]). Memory in GiB.
fn trace_pass(
    state: &JobState,
    grants: &[JobRecord],
    slots: usize,
    free: Option<&Resources>,
    full: &Resources,
) {
    let left = state.ready_left(grants, free.unwrap_or(&Resources::UNLIMITED), full);
    let waiting = |what: &str| left.get(what).copied().unwrap_or(0);
    let gib = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
    let in_flight = state.attempts.values().filter(|a| a.open() && !a.lost).count();
    tracing::info!(
        counter = "sched",
        in_flight = in_flight + grants.len(),
        granted = grants.len(),
        free_slots = slots,
        free_cpu = free.map(|f| f.cpu),
        free_memory_gib = free.map(|f| gib(f.memory)),
        free_gpu = free.map(|f| f.gpu),
        free_gpu_memory_gib = free.map(|f| gib(f.gpu_memory)),
        waiting_cpu = waiting("cpu"),
        waiting_memory = waiting("memory"),
        waiting_gpu = waiting("gpu"),
        waiting_gpu_memory = waiting("gpu_memory"),
        waiting_scratch = waiting("scratch"),
        waiting_slot = waiting("slot"),
    );
}

fn part_of(part: RecordPart) -> JobPart {
    match part {
        RecordPart::Plans => JobPart::Plans,
        RecordPart::Attempts => JobPart::Attempts,
        RecordPart::State => JobPart::State,
    }
}

/// One record file of a durable step ([`Coordinator::write_files`]).
enum RecordFile {
    /// Adjacent records of one folder of a job.
    Job(JobId, RecordPart, Vec<JobRecord>),
    /// Records of `cache/`.
    Cache(Vec<cache::CacheRecord>),
}

impl RecordFile {
    /// The files of job records, in their order: one for each run of the same folder.
    fn of(records: Vec<JobRecord>) -> Vec<RecordFile> {
        let mut files: Vec<RecordFile> = Vec::new();
        for r in records {
            match files.last_mut() {
                Some(RecordFile::Job(job, part, batch)) if *job == r.job() && *part == r.part() => {
                    batch.push(r);
                }
                _ => files.push(RecordFile::Job(r.job(), r.part(), vec![r])),
            }
        }
        files
    }

    fn len(&self) -> usize {
        match self {
            RecordFile::Job(_, _, records) => records.len(),
            RecordFile::Cache(records) => records.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The label of its durable step for the test hook ([`Stops`]).
    fn label(&self) -> String {
        match self {
            RecordFile::Job(_, _, records) => {
                let names: Vec<&str> = records.iter().map(JobRecord::name).collect();
                format!("records {}", names.join(" "))
            }
            RecordFile::Cache(_) => "completions".into(),
        }
    }

    fn add_to(&self, group: &mut RecordGroup) -> Result<(), ProjectError> {
        match self {
            RecordFile::Job(job, part, records) => {
                group.add(Stream::Job { job: job.0, part: part_of(*part) }, records)
            }
            RecordFile::Cache(records) => group.add(Stream::Cache, records),
        }
    }
}

/// The highest job id that a record names in a field `job`, at any depth (0: none).
fn highest_job(value: &toml::Value) -> u64 {
    match value {
        toml::Value::Table(t) => highest_job_in(t),
        toml::Value::Array(a) => a.iter().map(highest_job).max().unwrap_or(0),
        _ => 0,
    }
}

fn highest_job_in(table: &toml::Table) -> u64 {
    table
        .iter()
        .map(|(k, v)| match (k.as_str(), v) {
            ("job", toml::Value::String(s)) => parallaxcraft_types::u64_text::parse(s).unwrap_or(0),
            ("job", toml::Value::Integer(n)) => u64::try_from(*n).unwrap_or(0),
            _ => highest_job(v),
        })
        .max()
        .unwrap_or(0)
}

/// A record of the document with the highest job id that it names, typed side by side by
/// [`Coordinator::load`].
struct Naming<T> {
    highest_job: u64,
    record: T,
}

impl<'de, T: serde::de::DeserializeOwned> Deserialize<'de> for Naming<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let table = toml::Table::deserialize(deserializer)?;
        let highest_job = highest_job_in(&table);
        let record = toml::Value::Table(table).try_into().map_err(serde::de::Error::custom)?;
        Ok(Self { highest_job, record })
    }
}

fn record_error(e: impl std::fmt::Display) -> CoordError {
    CoordError::Record(e.to_string())
}

impl Coordinator {
    /// Rebuilds the state of every job from the project's recovery set, then records what
    /// recovery requires. A read-only project gives the state and records nothing.
    pub fn load(project: Arc<Project>, measure: MeasureSizes) -> Result<Self, CoordError> {
        let log = match project.take_open_log() {
            Some(log) => log,
            None => project.log()?,
        };
        let mut exports = Exports::default();
        let mut decided: Vec<Decision> = Vec::new();
        let mut cache_records = Vec::new();
        let mut quarantines = Vec::new();
        let mut cleanup = cleanup::CleanupState::default();
        // Job folders live in run/, which can be deleted while no job runs: a new job id stays
        // above every id that the records of the document still name.
        let mut job_floor = 0;
        // The records of the document first, then those of one job after another: no record of a
        // job depends on another stream, and the records of all jobs are never in memory
        // together (pxc-79nw). The files of a stream are typed side by side (pxc-44s2).
        project.read_log(&log, &[Stream::Heads], &mut |_, head: Naming<HeadRecord>| {
            job_floor = job_floor.max(head.highest_job);
            // Publication decisions name a commit; setup edits have their own table.
            if head.record.decision.contains_key("commit") {
                decided.push(toml::Value::Table(head.record.decision).try_into().map_err(record_error)?);
            }
            Ok::<(), CoordError>(())
        })?;
        project.read_log(&log, &[Stream::Exports], &mut |_, export: Naming<ExportRecord>| {
            job_floor = job_floor.max(export.highest_job);
            exports.apply(&export.record).map_err(CoordError::Record)
        })?;
        project.read_log(&log, &[Stream::Cache], &mut |_, cached: Naming<cache::CacheRecord>| {
            job_floor = job_floor.max(cached.highest_job);
            cache_records.push(cached.record);
            Ok::<(), CoordError>(())
        })?;
        project.read_log(&log, &[Stream::Cleanup], &mut |_, record: CleanupRecord| {
            if let CleanupRecord::Quarantine(q) = &record {
                quarantines.push(q.clone());
            }
            cleanup.apply(&record);
            Ok::<(), CoordError>(())
        })?;
        let mut coord = Self {
            project,
            jobs: BTreeMap::new(),
            measure,
            exports,
            cache: Vec::new(),
            bindings: cache::Bindings::default(),
            quarantines,
            cleanup,
            looked: Default::default(),
            hits: Vec::new(),
            guessed: None,
            timings: Default::default(),
            written: 0,
            stops: None,
            pause_request: None,
            gpu_device: None,
            observer: None,
            waiting: BTreeMap::new(),
            notices: 0,
            wait_shown_after: WAIT_SHOWN,
            memory_wait_limit: MEMORY_WAIT_LIMIT,
            refused: None,
            speed_rule: None,
            cpu_in_gpu_steps: true,
            started: std::sync::Mutex::default(),
            job_floor,
            free_space: None,
            declared: BTreeMap::new(),
            checkpoint: None,
            checkpoint_due: false,
            checkpoint_at: std::time::Instant::now(),
            measured_since: false,
            planning_only: false,
            dry_staging: BTreeMap::new(),
        };
        for record in cache_records {
            coord.apply_cache(record);
        }
        // One job after another: its state, what recovery must still record for it, and then
        // only what a resting job keeps. The newest job stays whole: the likely one to go on.
        let read_only = coord.project.read_only().is_some();
        let recorded: std::collections::BTreeSet<(JobId, AttemptId)> = if read_only {
            Default::default()
        } else {
            coord.completions().iter().map(|c| (c.job, c.attempt)).collect()
        };
        let ids: std::collections::BTreeSet<JobId> = log
            .streams()
            .filter_map(|s| match s {
                Stream::Job { job, .. } => Some(JobId(job)),
                _ => None,
            })
            .collect();
        let newest = ids.last().copied();
        // Commits with no completion record, and jobs with a decision that is not recorded.
        let mut missing: Vec<Vec<cache::CacheRecord>> = Vec::new();
        let mut undecided: std::collections::BTreeSet<JobId> = Default::default();
        for &id in &ids {
            let Some(state) = kept::read_job(&coord.project, &log, id)? else { continue };
            if !read_only {
                missing.push(
                    coord.completion_records(
                        state
                            .tasks
                            .values()
                            .filter_map(|t| t.commit?.attempt)
                            .filter(|a| !recorded.contains(&(id, *a)))
                            .map(|a| (&state, a)),
                    ),
                );
                if state.attempts.values().any(|a| a.open() && !a.lost)
                    || !state.pending_decisions().is_empty()
                {
                    undecided.insert(id);
                }
            }
            let kept = if Some(id) == newest {
                Kept::Whole(Box::new(state))
            } else {
                Kept::resting(&state, measure)
            };
            coord.jobs.insert(id, kept);
        }
        if read_only {
            return Ok(coord);
        }
        // A quarantine record whose move a stop left out: moved now, only while the location
        // still holds its damaged bytes.
        coord.finish_quarantines();
        // Each open export intent is resolved before anything goes on; a durable `published`
        // ends its stage also when the stage end is missing, and is never made again.
        let open: Vec<String> =
            coord.exports.ops().iter().filter(|o| o.outcome.is_none()).map(|o| o.intent.op.clone()).collect();
        for op in open {
            let Some(job) = coord.exports.op(&op).map(|o| o.intent.job) else { continue };
            if let Exported::Paused(reason, detail) = coord.resolve_export(&op)?
                && coord.head(job).is_some_and(|j| j.status == JobStatus::Running)
            {
                coord.write(vec![JobRecord::Pause { job, reason, task: None, detail }])?;
            }
        }
        let published: Vec<String> = coord
            .exports
            .ops()
            .iter()
            .filter(|o| o.outcome == Some(ExportOutcome::Published))
            .map(|o| o.intent.op.clone())
            .collect();
        for op in published {
            coord.remove_backup(&op)?;
            coord.export_stage_end(&op)?;
        }
        // A stop between a commit and its completion record: the record is written now. Two jobs
        // can have a commit of one key: the first record binds it.
        for mut records in missing {
            records.retain(|r| coord.bindings.accepts(r));
            coord.write_files(vec![RecordFile::Cache(records)])?;
        }
        for d in decided {
            if coord.stage_ended(d.job, &d.stage) == Some(false) {
                // The stage end takes effect at its head, also with no "stage done" record.
                let end = JobRecord::StageEnd {
                    job: d.job,
                    stage: d.stage,
                    outcome: StageOutcome::Ok { published: Some(d.result) },
                };
                coord.write(vec![end])?;
            }
        }
        for id in ids {
            // A job that a record of this recovery changed is whole too: its decisions follow
            // from the state with the record.
            match coord.jobs.get(&id) {
                Some(kept) if kept.whole().is_some() || undecided.contains(&id) => {}
                _ => continue,
            }
            coord.wake(id)?;
            let state = coord.job(id)?;
            // The workers of the earlier epoch are gone: their open attempts are lost.
            let lost: Vec<JobRecord> = state
                .attempts
                .iter()
                .filter(|(_, a)| a.open() && !a.lost)
                .flat_map(|(n, _)| state.lost(*n))
                .collect();
            coord.write(lost)?;
            let pending = coord.job(id)?.pending_decisions();
            coord.write(pending)?;
            if Some(id) != newest {
                coord.rest(id);
            }
        }
        Ok(coord)
    }

    pub fn project(&self) -> &Arc<Project> {
        &self.project
    }

    /// Sets the test hook of the durable steps (tests only; a coordinator stopped by it is
    /// dropped and the project is opened again, as after a process stop).
    pub fn set_stops(&mut self, stops: Option<Stops>) {
        self.stops = stops;
    }

    /// A durable step: the test hook may stop the coordinator before it.
    fn step(&self, label: &str) -> Result<(), CoordError> {
        match &self.stops {
            Some(stop) if stop(label) => Err(CoordError::Stopped(label.to_string())),
            _ => Ok(()),
        }
    }

    /// A storage fault that the test hook injects into the I/O of a step: asked as
    /// `"<label> fails"`, `true` gives an error, as a failing disk would (the failed-flush case
    /// of plans/fv/jobs.md §4.6 "Tests").
    fn fault(&self, label: &str) -> std::io::Result<()> {
        match &self.stops {
            Some(hook) if hook(&format!("{label} fails")) => {
                Err(std::io::Error::other(format!("injected fault: {label}")))
            }
            _ => Ok(()),
        }
    }

    /// The real output paths of the published export of a stage of a job (app §3.5: the
    /// result names them, fallback outputs included); empty when it published none.
    pub fn exported_paths(&self, job: JobId, stage: &str) -> Vec<std::path::PathBuf> {
        self.exports
            .ops()
            .iter()
            .filter(|o| {
                o.intent.job == job && o.intent.stage == stage && o.outcome == Some(ExportOutcome::Published)
            })
            .flat_map(ExportOp::paths)
            .collect()
    }

    /// The completions of `cache/`, also those of repair records, in the project order.
    pub fn completions(&self) -> Vec<&cache::Completion> {
        self.cache
            .iter()
            .filter_map(|r| match r {
                cache::CacheRecord::Completion(c) => Some(c),
                cache::CacheRecord::Repair(r) => Some(&r.completion),
                cache::CacheRecord::Retirement(_)
                | cache::CacheRecord::ItemRetirement(_)
                | cache::CacheRecord::ItemRepair(_) => None,
            })
            .collect()
    }

    /// The records of `cache/`, in the project order.
    pub fn cache_records(&self) -> &[cache::CacheRecord] {
        &self.cache
    }

    /// The bindings of the cache keys.
    pub fn bindings(&self) -> &cache::Bindings {
        &self.bindings
    }

    /// The quarantine decisions of `cleanup/`, in the project order.
    pub fn quarantines(&self) -> &[Quarantine] {
        &self.quarantines
    }

    /// The completion records of committed attempts (one batch), each read from its state with
    /// the commit applied. A task that reads the source folders adds none: it is not a pure
    /// computation. A key whose binding was retired gets a repair record; a key that another
    /// record binds gets none (only a repair adds a second record for a key).
    fn completion_records<'a>(
        &self,
        committed: impl Iterator<Item = (&'a JobState, AttemptId)>,
    ) -> Vec<cache::CacheRecord> {
        // The keys of this batch: the first record of a key in it is the one that binds.
        let mut keys = std::collections::BTreeSet::new();
        let mut item_keys = std::collections::BTreeSet::new();
        let mut records = Vec::new();
        for (state, attempt) in committed {
            let Some(a) = state.attempts.get(&attempt) else { continue };
            let Some(task) = state.tasks.get(&a.task).filter(|t| !t.spec.reads_sources) else { continue };
            let Some(commit) = task.commit.filter(|c| c.attempt == Some(attempt)) else { continue };
            let inputs = state.bound_inputs(&task.spec);
            let c = cache::Completion::of(
                state.job,
                attempt,
                a.variant,
                &task.spec,
                inputs,
                commit.output,
                task.status,
                &task.items,
            );
            let key = c.key;
            // The item keys of the batch whose binding was retired: this batch's results bind
            // them again (an item repair by a new computation).
            let item_repairs: Vec<cache::CacheRecord> = c
                .item_results
                .iter()
                .filter_map(|e| {
                    let (replaces, decision) = self.bindings.item_retired(&e.key)?;
                    Some(cache::CacheRecord::ItemRepair(cache::ItemRepair {
                        key: e.key,
                        replaces,
                        decision: decision.clone(),
                        binding: c.binding(),
                    }))
                })
                .collect();
            let record = match self.bindings.retired(&key) {
                Some((replaces, decision)) => cache::CacheRecord::Repair(cache::Repair {
                    replaces,
                    decision: decision.clone(),
                    completion: c,
                }),
                None => cache::CacheRecord::Completion(c),
            };
            if self.bindings.accepts(&record) && keys.insert(key) {
                records.push(record);
                for repair in item_repairs {
                    if let cache::CacheRecord::ItemRepair(r) = &repair
                        && item_keys.insert(r.key)
                    {
                        records.push(repair);
                    }
                }
            }
        }
        records
    }

    /// The times of the stages of a job that ran in this process, by step id (a run report:
    /// plans/speed.md §S7). A stage that ended before this process has none.
    pub fn timings(&self, job: JobId) -> BTreeMap<String, speed::StageTiming> {
        self.timings.of(job)
    }

    /// The measured use of each task class of a job that ran in this process
    /// ([`speed::kind_class`]): the engine adds it to the speed history.
    pub fn class_uses(&self, job: JobId) -> BTreeMap<String, speed::KindUse> {
        self.timings.classes(job)
    }

    /// Makes records durable (one batch for each run of the same folder) and applies them, then
    /// confirms them with one durable mark.
    pub fn write(&mut self, records: Vec<JobRecord>) -> Result<(), CoordError> {
        self.write_files(RecordFile::of(records))
    }

    /// Makes the record files of one step durable in their order, confirms them with one
    /// durable mark, and applies them; then shows the jobs they changed to the observer. One
    /// group of flushes for the step, however many files it has ([`Project::append_group`]).
    fn write_files(&mut self, mut files: Vec<RecordFile>) -> Result<(), CoordError> {
        // The deferred hits come first: they were decided before these records.
        if !self.hits.is_empty() {
            let mut first = RecordFile::of(std::mem::take(&mut self.hits));
            first.append(&mut files);
            files = first;
        }
        files.retain(|f| !f.is_empty());
        if files.is_empty() {
            return Ok(());
        }
        // A test stop before a file of the step: the files before it are durable, with no mark,
        // as a process stop there leaves them.
        let stopped = files.iter().enumerate().find_map(|(n, f)| Some((n, self.step(&f.label()).err()?)));
        if let Some((n, _)) = &stopped {
            files.truncate(*n);
        }
        for file in &files {
            if let RecordFile::Job(job, ..) = file {
                self.wake(*job)?;
            }
        }
        let mut group = RecordGroup::default();
        for file in &files {
            file.add_to(&mut group)?;
        }
        let (durable, done) = {
            let n: usize = files.iter().map(RecordFile::len).sum();
            let _records = tracing::info_span!("coord.records", n, files = files.len()).entered();
            match &stopped {
                None => self.project.append_group(group),
                Some(_) => self.project.append_group_unmarked(group),
            }
        };
        let mut jobs = Vec::new();
        for file in files.into_iter().take(durable) {
            self.apply_file(file, &mut jobs)?;
        }
        done?;
        if let Some((_, stop)) = stopped {
            return Err(stop);
        }
        for job in jobs {
            self.observe(job);
        }
        Ok(())
    }

    /// Applies a durable record file; `jobs` gets the job that it changed.
    fn apply_file(&mut self, file: RecordFile, jobs: &mut Vec<JobId>) -> Result<(), CoordError> {
        match file {
            RecordFile::Cache(records) => {
                for record in records {
                    self.apply_cache(record);
                }
            }
            RecordFile::Job(job, _, records) => {
                self.written += 1;
                for r in &records {
                    match self.jobs.get_mut(&job) {
                        Some(Kept::Whole(state)) => state.apply(r)?,
                        Some(Kept::Resting(_)) => {
                            return Err(CoordError::Record(format!("a record of job {job}, which rests")));
                        }
                        None => {
                            self.jobs.insert(job, Kept::Whole(Box::new(JobState::created(r)?)));
                        }
                    }
                    self.timings.note(r, self.jobs.get(&job).and_then(Kept::whole));
                }
                if !jobs.contains(&job) {
                    jobs.push(job);
                }
            }
        }
        Ok(())
    }

    /// Shows what `job` waits for (or that it waits no more) to the observer, when it changed.
    fn show_waiting(&mut self, job: JobId, waiting: Option<String>) {
        if self.waiting.get(&job) == waiting.as_ref() {
            return;
        }
        match waiting {
            Some(w) => self.waiting.insert(job, w),
            None => self.waiting.remove(&job),
        };
        self.notices += 1;
        self.observe(job);
    }

    /// Shows the state of `job` to the observer.
    fn observe(&mut self, job: JobId) {
        if let (Some(observe), Some(state)) =
            (self.observer.as_mut(), self.jobs.get(&job).and_then(Kept::whole))
        {
            observe(state, self.written + self.notices, self.waiting.get(&job).map(String::as_str));
        }
    }

    /// Sets whether the CPU may take a GPU step's task in place of a busy GPU in the next runs.
    pub fn set_cpu_in_gpu_steps(&mut self, on: bool) {
        self.cpu_in_gpu_steps = on;
    }

    /// Sets the measured speeds of the speed rule for the next runs (`None`: off).
    pub fn set_speed_rule(&mut self, rule: Option<SpeedRule>) {
        self.speed_rule = rule;
    }

    /// Sets how the run reads the free space of the project store (the storage check before
    /// the grants of a planned stage; plans/fv/jobs.md §4.12).
    pub fn set_free_space(&mut self, free: Option<FreeSpace>) {
        self.free_space = free;
    }

    /// The check of declared storage before the first grant of a plan round: a pause
    /// record when a stage's layers cannot fit the free space.
    fn storage_check(&mut self, job: JobId, planner: &dyn Planner) -> Result<Option<JobRecord>, CoordError> {
        let state = self.jobs.get(&job).and_then(Kept::whole).ok_or(CoordError::NoJob(job))?;
        Ok(Self::storage_check_on(self.free_space.as_ref(), &mut self.declared, state, planner))
    }

    /// [`Self::storage_check`] on `state`.
    fn storage_check_on(
        free: Option<&FreeSpace>,
        declared: &mut DeclaredLayers,
        state: &JobState,
        planner: &dyn Planner,
    ) -> Option<JobRecord> {
        let free = free.and_then(|f| f())?;
        state.storage_shortfall(free, |stage| {
            // A later round of a generation whose first declared nothing declares nothing either:
            // the planner is not asked again for each round of a stage with no layers.
            let first = (state.job, stage.spec.id.clone(), stage.generation, 0);
            if declared.range(first..).next().is_some_and(|((j, s, g, _), d)| {
                (*j, s.as_str(), *g) == (state.job, stage.spec.id.as_str(), stage.generation) && d.is_none()
            }) {
                return None;
            }
            declared
                .entry((state.job, stage.spec.id.clone(), stage.generation, stage.tasks.len()))
                .or_insert_with(|| planner.storage(state, &stage.spec))
                .clone()
        })
    }

    /// The stage declared layers in its newest plan generation: a later round of it has its
    /// storage check before its grants.
    fn declares_layers(&self, job: JobId, stage: &parallaxcraft_jobs::StageState) -> bool {
        let first = (job, stage.spec.id.clone(), stage.generation, 0);
        self.declared
            .range(first..)
            .take_while(|((j, s, g, _), _)| {
                (*j, s.as_str(), *g) == (job, stage.spec.id.as_str(), stage.generation)
            })
            .any(|(_, d)| d.is_some())
    }

    /// What a running job waits for, when its progress shows it.
    pub fn waiting(&self, job: JobId) -> Option<&str> {
        self.waiting.get(&job).map(String::as_str)
    }

    /// Sets how long ready tasks wait before the progress says so (tests; else [`WAIT_SHOWN`]).
    pub fn set_wait_shown_after(&mut self, after: std::time::Duration) {
        self.wait_shown_after = after;
    }

    /// Sets how long ready work waits for memory that other programs use before its job pauses
    /// (tests; else [`MEMORY_WAIT_LIMIT`]).
    pub fn set_memory_wait_limit(&mut self, limit: std::time::Duration) {
        self.memory_wait_limit = limit;
    }

    /// Sets the flag by which a front end pauses the job that [`Coordinator::run`] runs: when
    /// it is set, the run writes a user pause, lets the attempts in flight end, and returns.
    pub fn set_pause_request(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.pause_request = flag;
    }

    /// The GPU device of the next runs, one line, for their grant records (`None`: no GPU); with
    /// several GPUs the first, for the measured speeds of a pass (each grant names its own:
    /// [`parallaxcraft_jobs::Executor::free_devices`]).
    pub fn set_gpu_device(&mut self, device: Option<String>) {
        self.gpu_device = device;
    }

    /// Sets the watcher of job progress (the state after each durable batch).
    pub fn set_observer(&mut self, observer: Option<Observer>) {
        self.observer = observer;
    }

    /// Sets the keeper that a run tells what its job measured so far, when a stage ends, the
    /// job pauses, or an attempt ends for memory: what a run cut short (a time limit, a kill)
    /// measured is not lost with it.
    pub fn set_checkpoint(&mut self, checkpoint: Option<Checkpoint>) {
        self.checkpoint = checkpoint;
    }

    /// Tells the checkpoint what `job` measured, when a stage of it ended, it paused, or an
    /// attempt ended for memory since `seen` (stages ended, paused) was taken, and every
    /// [`CHECKPOINT_EVERY`] while attempts commit: a run cut in a long stage (a time limit, a
    /// kill) keeps the use of the attempts that committed (pxc-fftv: 15-minute slices of a C6
    /// stage of hours kept only their memory ends).
    fn check_point(&mut self, job: JobId, seen: &mut Option<(usize, bool)>) {
        let Some(state) = self.jobs.get(&job).and_then(Kept::whole) else { return };
        let now = (state.stages.iter().filter(|s| s.end.is_some()).count(), state.pause.is_some());
        let changed = seen.is_some_and(|s| s != now);
        *seen = Some(now);
        let timed = self.measured_since && self.checkpoint_at.elapsed() >= CHECKPOINT_EVERY;
        if !(changed || self.checkpoint_due || timed) {
            return;
        }
        self.checkpoint_due = false;
        self.measured_since = false;
        self.checkpoint_at = std::time::Instant::now();
        if let Some(keep) = self.checkpoint.as_mut() {
            keep(state, &self.timings.classes(job));
        }
    }

    /// Pauses a job by the user's request: the pause is durable before the answer. A job that
    /// is paused, cancelled, or ended is left as it is.
    pub fn pause(&mut self, job: JobId) -> Result<(), CoordError> {
        let state = self.state(job)?;
        if state.pause.is_some() || state.cancelled || state.ended {
            return Ok(());
        }
        let detail = "the user paused the job".to_string();
        self.write(vec![JobRecord::Pause { job, reason: PauseReason::User, task: None, detail }])
    }

    /// Creates a job: `job.toml` (the request, written once) and the `created` decision are
    /// durable before the job is confirmed. One request id gives at most one job.
    pub fn create_job(
        &mut self,
        request: &[u8],
        request_id: &str,
        revision: ContentHash,
        stages: Vec<StageSpec>,
        policy: FailurePolicy,
    ) -> Result<JobId, CoordError> {
        let request_hash = parallaxcraft_artifact::plain_hash(request);
        if let Some(existing) = self.job_of_request(request_id) {
            return if existing.request_hash == request_hash {
                Ok(existing.job)
            } else {
                Err(CoordError::Record(format!("the request id {request_id} names another request")))
            };
        }
        let mut id =
            self.jobs.keys().next_back().map_or(1, |j| j.0 + 1).max(self.job_floor.saturating_add(1));
        loop {
            // A job.toml with no `created` decision (a stop between the two) keeps its id.
            match self.project.write_once(&format!("{}/{id}", layout::JOBS), "job.toml", request) {
                Ok(()) => break,
                Err(ProjectError::NameUsed(_)) if id < u64::MAX => id += 1,
                Err(e) => return Err(e.into()),
            }
        }
        let job = JobId(id);
        let created =
            JobRecord::Created { job, request_id: request_id.into(), request_hash, revision, stages, policy };
        self.write(vec![created])?;
        Ok(job)
    }

    /// Reads the request of a job (`jobs/<id>/job.toml`).
    pub fn request(&self, job: JobId) -> Result<Vec<u8>, CoordError> {
        Ok(self.project.read_file(&format!("{}/{job}/job.toml", layout::JOBS))?)
    }

    /// Cancels a job: the cancel and the retirement of its open attempts are durable before
    /// the answer; later publication of the job is refused.
    pub fn cancel(&mut self, job: JobId) -> Result<(), CoordError> {
        let records = self.job(job)?.cancel();
        self.write(records)?;
        // An open export of the job: a cancel durable before the publication undoes it; a
        // publication that took place stays.
        let open: Vec<String> = self.exports.open_of(job).map(|o| o.intent.op.clone()).collect();
        for op in open {
            self.resolve_export(&op)?;
            self.export_stage_end(&op)?;
        }
        self.finish(job)
    }

    /// The stage end of a published export whose stage has none: the durable `published`
    /// outcome ends the stage, also with no "stage done" record.
    fn export_stage_end(&mut self, op: &str) -> Result<(), CoordError> {
        let Some(o) = self.exports.op(op).filter(|o| o.outcome == Some(ExportOutcome::Published)) else {
            return Ok(());
        };
        let (job, stage, outcome) = (o.intent.job, o.intent.stage.clone(), o.stage_outcome());
        if self.stage_ended(job, &stage) == Some(false) {
            self.write(vec![JobRecord::StageEnd { job, stage, outcome }])?;
        }
        Ok(())
    }

    /// Resumes a paused job.
    pub fn resume(&mut self, job: JobId) -> Result<(), CoordError> {
        let records = self.job(job)?.resume();
        self.write(records)
    }

    fn finish(&mut self, job: JobId) -> Result<(), CoordError> {
        if !self.jobs.contains_key(&job) {
            return Ok(());
        }
        // An export operation of a step that ended, or of a cancelled job, with no staged set
        // publishes nothing: its files go.
        if !self.planning_only {
            self.discard_unstaged(job, false)?;
        }
        let state = self.job(job)?;
        let mut records = state.passed_on_ends();
        // An open export intent with a staged set gives the job no final result.
        if self.exports.open_of(job).all(|o| o.staged.is_none()) {
            // The job end is decided on the state with the passed-on ends (a copy only when
            // there are some: this runs twice in every pass of a run).
            let end = if records.is_empty() {
                state.job_end()
            } else {
                let mut after = state.clone();
                for r in &records {
                    after.apply(r)?;
                }
                after.job_end()
            };
            // A job that ends leaves no export operation open: one with no staged set ends
            // with nothing published.
            if end.is_some() && !self.planning_only {
                self.discard_unstaged(job, true)?;
            }
            records.extend(end);
        }
        self.write(records)
    }

    /// The planning of a run with no attempt (plans/fv/jobs.md §4.12 "Preflight", row M1-07
    /// "what runs again"): the passes of [`Coordinator::run`] that need no task to run, until
    /// one changes nothing: stage reuse, plan rounds of the stages whose inputs are bound, and
    /// the task lookups (checked hits). No grant, no commit of a stage, no store write: a stage
    /// that has tasks to run stays open, and the stages after it stay unplanned. On a dry
    /// project ([`parallaxcraft_project::Project::open_dry`]) its records stay in memory.
    pub fn plan_only(&mut self, job: JobId, planner: &dyn Planner) -> Result<(), CoordError> {
        self.wake(job)?;
        self.timings.quiet = true;
        self.planning_only = true;
        let planned = self.plan_only_loop(job, planner);
        self.planning_only = false;
        planned
    }

    fn plan_only_loop(&mut self, job: JobId, planner: &dyn Planner) -> Result<(), CoordError> {
        loop {
            let written = self.written;
            self.finish(job)?;
            let state = self.state(job)?;
            if state.ended || state.cancelled || state.pause.is_some() {
                return Ok(());
            }
            self.plan_ready_stages(job, planner, None)?;
            self.lookups(job)?;
            self.finish(job)?;
            if self.written == written {
                return Ok(());
            }
        }
    }

    /// Runs a job until it ends, pauses with no attempt in flight, or `cancel` is set.
    /// Every other job rests from here on: the memory is the run's.
    pub fn run(
        &mut self,
        job: JobId,
        planner: &dyn Planner,
        executor: &dyn Executor,
        node: &str,
        cancel: &AtomicBool,
    ) -> Result<(), CoordError> {
        self.wake(job)?;
        self.rest_others(job);
        self.refused = None;
        let ran = self.run_loop(job, planner, executor, node, cancel);
        // A job that ends or pauses here waits for nothing any more.
        self.show_waiting(job, None);
        ran
    }

    fn run_loop(
        &mut self,
        job: JobId,
        planner: &dyn Planner,
        executor: &dyn Executor,
        node: &str,
        cancel: &AtomicBool,
    ) -> Result<(), CoordError> {
        let mut in_flight: Vec<AttemptId> = Vec::new();
        // Since when ready work waits only for other processes, and when the run last said so.
        let mut waiting: Option<(std::time::Instant, Option<std::time::Instant>)> = None;
        // Since when a ready task has had no free slot of its class (shown after
        // `wait_shown_after`).
        let mut ready_waits: Option<std::time::Instant> = None;
        // What the last pass said a ready task waits for (a mark of the run's trace when it
        // changes).
        let mut last_wait: Option<String> = None;
        // The stages ended and the pause at the last checkpoint.
        let mut seen = None;
        loop {
            self.check_point(job, &mut seen);
            let written = self.written;
            let mut waits = false;
            if cancel.load(Ordering::Relaxed) && !self.state(job)?.cancelled {
                self.cancel(job)?;
                for a in &in_flight {
                    executor.stop(job, *a);
                }
            }
            if self.pause_request.as_ref().is_some_and(|p| p.load(Ordering::SeqCst)) {
                self.pause(job)?;
            }
            self.finish(job)?;
            // Layers whose closed consumer set has ended go now, during the stage.
            self.release_layers(job)?;
            let state = self.state(job)?;
            if state.ended && in_flight.is_empty() {
                return Ok(());
            }
            if !state.cancelled && state.pause.is_none() {
                let granting = Granting { node, executor, in_flight: &mut in_flight };
                let ended = self.ended_stages(job)?;
                self.plan_ready_stages(job, planner, Some(granting))?;
                self.commit_done_stages(job, planner)?;
                self.finish(job)?;
                // The stages that read a stage that ended just now are planned at once, not after
                // the next end of an attempt in flight, which another stage's long task can keep
                // minutes away (pxc-q3eb: gopro-415's C10 was planned 215 s after C8 ended, one
                // C6 tile for C9's empty step and one for C10).
                if self.ended_stages(job)? > ended {
                    continue;
                }
                // A released layer that a replacement plan needs again is made again first.
                if self.remake_released(job)? {
                    continue;
                }
                // The task lookup before the first attempt of each ready task: a checked
                // binding is its result, and it gets no grant.
                if self.lookups(job)? {
                    continue;
                }
                // The check before the grants: a stage whose declared layers cannot fit the
                // free space, or a task that cannot fit the full budget of the node, pauses the
                // job with the shortfall, before any grant of it.
                if let Some(pause) = self.storage_check(job, planner)? {
                    self.write(vec![pause])?;
                    continue;
                }
                let full = executor.budget().unwrap_or(Resources::UNLIMITED);
                let state = self.state(job)?;
                let pause = state
                    .memory_preflight(&full, |stage| planner.least_memory(state, &stage.spec))
                    .or_else(|| state.shortfall(&full));
                if let Some(pause) = pause {
                    let records = Self::split_or_pause(state, pause, planner, &full);
                    self.write(records)?;
                    continue;
                }
                let (grants, waits_for) = self.choose_grants(self.state(job)?, node, executor, &full);
                if waits_for != last_wait {
                    tracing::info!(mark = "sched.wait", why = waits_for.as_deref().unwrap_or("nothing"));
                    last_wait.clone_from(&waits_for);
                }
                // Ready work that fits the node but not what other processes leave free now.
                waits = grants.is_empty()
                    && !self.state(job)?.grants_within(node, 1, &Resources::UNLIMITED, &full).is_empty();
                // The grants are durable before the worker gets the tasks.
                self.write(grants.clone())?;
                self.start_granted(job, &grants, &full, &mut in_flight, executor)?;
                match waits_for {
                    Some(what) => {
                        let since = *ready_waits.get_or_insert_with(std::time::Instant::now);
                        if since.elapsed() >= self.wait_shown_after {
                            self.show_waiting(job, Some(what));
                        }
                    }
                    // A grant after a refusal: still the same wait until an attempt runs.
                    None if self.refused.is_some() => {}
                    None => {
                        ready_waits = None;
                        self.show_waiting(job, None);
                    }
                }
            }
            if in_flight.is_empty() {
                // Nothing runs: go on while this pass wrote records, or while ready work waits
                // for resources that other processes of the workstation hold (waiting is no
                // shortfall); else the job has ended, is paused, or waits for nothing that can
                // come.
                if self.written == written && !waits {
                    return Ok(());
                }
                if self.written == written {
                    let (since, said) = waiting.get_or_insert((std::time::Instant::now(), None));
                    let waited = since.elapsed();
                    // Memory that other programs use may never come back; reservations of other
                    // processes of the workstation end with their tasks (pxc-7x6w).
                    let note = (waited >= self.memory_wait_limit / MEMORY_SPLIT_SHARE
                        && executor.held_elsewhere().is_empty())
                    .then(|| {
                        executor.memory_note().or_else(|| self.refused.as_ref().map(|r| r.detail.clone()))
                    })
                    .flatten();
                    // A task that can be cut runs as parts that fit what is free now (pxc-g952s).
                    if note.is_some()
                        && let Some(free) = executor.free()
                        && let Some(records) = Self::split_to_fit(
                            self.state(job)?,
                            planner,
                            &free,
                            &executor.budget().unwrap_or(Resources::UNLIMITED),
                        )
                    {
                        self.write(records)?;
                        waiting = None;
                        continue;
                    }
                    if waited >= self.memory_wait_limit
                        && let Some(note) = note
                    {
                        let detail = format!(
                            "ready tasks waited {} min for memory with nothing of this job running: {note}; \
                             the job is paused: close programs or give the tasks a larger memory budget, \
                             then continue it",
                            since.elapsed().as_secs() / 60
                        );
                        let pause = JobRecord::Pause {
                            job,
                            reason: PauseReason::ResourceShortfall,
                            task: None,
                            detail,
                        };
                        self.write(vec![pause])?;
                        waiting = None;
                        continue;
                    }
                    if since.elapsed() >= WAIT_WARN && said.is_none_or(|t| t.elapsed() >= WAIT_WARN_AGAIN) {
                        *said = Some(std::time::Instant::now());
                        let mut held = executor.held_elsewhere();
                        held.extend(executor.memory_note());
                        eprintln!(
                            "coordinator: job {} waits {} s for resources that other processes of \
                             the workstation hold: {}",
                            job.0,
                            since.elapsed().as_secs(),
                            if held.is_empty() { "none listed".into() } else { held.join("; ") }
                        );
                    }
                    std::thread::sleep(RESOURCE_POLL);
                    continue;
                }
                waiting = None;
                continue;
            }
            // A wait not shown yet wakes the loop when it is due, and so does the end of a hold.
            let show_at = ready_waits
                .filter(|_| !self.waiting.contains_key(&job))
                .map(|since| since + self.wait_shown_after)
                .into_iter()
                .chain(self.refused.as_ref().map(|r| r.until).filter(|t| *t > std::time::Instant::now()))
                .min();
            let finished = match self.wait_or_control(job, executor, cancel, show_at)? {
                Waited::Finished(f) => f,
                Waited::Idle => {
                    in_flight.clear();
                    continue;
                }
                // A cancel or a pause was asked: the loop makes it durable while the attempts
                // in flight run on.
                Waited::TimedOut => continue,
            };
            // The ends that are already there go with it: one durable batch of end records,
            // one of completion records, and the grants of the next pass, however many ended.
            let mut batch = vec![finished];
            while batch.len() < MAX_END_BATCH {
                match executor.wait_for(std::time::Duration::ZERO) {
                    Waited::Finished(f) => batch.push(f),
                    Waited::Idle | Waited::TimedOut => break,
                }
            }
            self.note_refusals(&batch);
            // Refused grants alone are no progress: the wait goes on.
            if self.refused.is_none() {
                waiting = None;
            }
            // A cancel or a pause that is asked for comes before any more grant.
            let asked = cancel.load(Ordering::Relaxed)
                || self.pause_request.as_ref().is_some_and(|p| p.load(Ordering::SeqCst));
            self.settle_ends(job, batch, &mut in_flight, executor, (!asked).then_some((node, planner)))?;
        }
    }

    /// The grants of one pass, on `state`, for what the executor has free now, and what the
    /// first ready task that they leave out waits for.
    fn choose_grants(
        &self,
        state: &JobState,
        node: &str,
        executor: &dyn Executor,
        full: &Resources,
    ) -> (Vec<JobRecord>, Option<String>) {
        if let Some(r) = self.refused.as_ref().filter(|r| std::time::Instant::now() < r.until) {
            return (Vec::new(), Some(format!("the worker refused the last grant: {}", r.detail)));
        }
        let free = executor.free().unwrap_or(Resources::UNLIMITED);
        let slots = executor.free_slots();
        // The measured times: the workstation's history (the rule), and where it has none this
        // run's attempts that ended so far, so a fresh workstation or a variant the history never
        // saw is measured from the first tasks of the run on (pxc-nwvs).
        let live = self.speed_rule.as_ref().map(|_| self.timings.classes(state.job)).unwrap_or_default();
        let device = self.gpu_device.as_deref();
        let class = |spec: &TaskSpec, v: u32| {
            let profile = spec.profile_of(v);
            let device = (profile != parallaxcraft_jobs::CPU_PROFILE).then_some(device).flatten();
            live.get(&speed::kind_class(&spec.kind, profile, device))
        };
        let work = |spec: &TaskSpec, v: u32| spec.work_size(v) as f64;
        let pass = match &self.speed_rule {
            Some(rule) => {
                let ms = |spec: &TaskSpec, v: u32| {
                    (rule.ms)(spec, v).or_else(|| {
                        let used = class(spec, v).filter(|u| u.items > 0)?;
                        Some(used.wall_ms as f64 / used.items as f64 * work(spec, v))
                    })
                };
                // The device use of a GPU attempt: of the history, else of this run.
                let held = |spec: &TaskSpec, v: u32| {
                    (rule.device)(spec, v).or_else(|| {
                        let d = class(spec, v)?.device_per_item()?;
                        Some(parallaxcraft_jobs::DeviceTime {
                            wait_ms: d.wait_ms * work(spec, v),
                            held_ms: d.held_ms * work(spec, v),
                        })
                    })
                };
                let started = self.started.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let now = std::time::Instant::now();
                let ran = |a: AttemptId| {
                    started.get(&(state.job, a)).map(|t| now.duration_since(*t).as_secs_f64() * 1000.0)
                };
                let times = PassTimes { ms: &ms, ran: &ran, device: &held };
                let pass = state.grant_pass(node, slots, &free, full, Some(&times));
                let mut grants = pass.grants;
                // A CPU variant in place of a busy GPU takes only what is left beyond the held
                // room.
                let beyond = pass.held.map_or(free, |room| free.minus(&room));
                if self.cpu_in_gpu_steps {
                    state.cpu_instead(node, &mut grants, slots, &beyond, full, &times);
                }
                grants
            }
            None => state.grant_pass(node, slots, &free, full, None).grants,
        };
        let mut grants = pass;
        // On a node with several GPUs each GPU grant goes to one of them, or waits when it fits
        // none (plans/fv/jobs.md §4.7 "GPU slots"); with one, every GPU grant names it.
        let devices = executor.free_devices();
        state.name_devices(&mut grants, &devices, full);
        if devices.is_empty() {
            state.name_device(&mut grants, self.gpu_device.as_deref());
        }
        if tracing::event_enabled!(tracing::Level::INFO, counter) {
            trace_pass(state, &grants, slots, executor.free().as_ref(), full);
        }
        // A wait for memory that other programs took says so (pxc-divi).
        let waits_for =
            state.waiting_for(&grants, slots, &free, full).map(|w| match executor.memory_note() {
                Some(note) if w.contains("for memory") || (full.unified && w.contains("GPU memory")) => {
                    format!("{w}: {note}")
                }
                _ => w,
            });
        (grants, waits_for)
    }

    /// Keeps the hold of the grants after the ends of `batch` ([`Refused`]): longer when the
    /// worker only refused, none when any attempt ended otherwise (what is free has changed).
    fn note_refusals(&mut self, batch: &[parallaxcraft_jobs::Finished]) {
        let refused = batch.iter().map(|f| match &f.end {
            AttemptEnd::NoFit { detail } => Some(detail),
            _ => None,
        });
        let Some(details) = refused.collect::<Option<Vec<_>>>() else {
            self.refused = None;
            return;
        };
        let Some(detail) = details.last() else { return };
        let times = self.refused.as_ref().map_or(0, |r| r.times);
        let hold = RESOURCE_POLL.saturating_mul(2u32.saturating_pow(times)).min(REFUSED_HOLD_MAX);
        self.refused = Some(Refused {
            times: times.saturating_add(1),
            until: std::time::Instant::now() + hold,
            detail: (*detail).clone(),
        });
    }

    /// Gives the worker the tasks of grants that are durable and confirmed; the assignments are
    /// read from the state with the grants applied.
    fn start_granted(
        &self,
        job: JobId,
        grants: &[JobRecord],
        full: &Resources,
        in_flight: &mut Vec<AttemptId>,
        executor: &dyn Executor,
    ) -> Result<(), CoordError> {
        let state = self.state(job)?;
        let mut assignments = Vec::new();
        let mut started = self.started.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        started.retain(|(j, a), _| *j != job || state.attempts.get(a).is_some_and(|a| a.open()));
        let now = std::time::Instant::now();
        for grant in grants {
            let JobRecord::Grant { attempt, task, variant, device, .. } = grant else { continue };
            let (Some(t), Some(resources)) = (state.tasks.get(task), state.granted(grant, full)) else {
                continue;
            };
            in_flight.push(*attempt);
            started.insert((job, *attempt), now);
            // The CPU slots of the grant: the runner's thread pool (pxc-0qk1).
            assignments.push(Assignment {
                job,
                attempt: *attempt,
                spec: t.spec.clone(),
                inputs: state.bound_inputs(&t.spec),
                resources,
                variant: *variant,
                device: device.clone(),
            });
        }
        drop(started);
        if !assignments.is_empty() {
            executor.start(assignments);
        }
        Ok(())
    }

    /// The plan rounds that can follow a batch of ends in the same durable step: those that the
    /// next pass would write first on `after`, the state with the ends applied, which gets them
    /// too. Only later rounds of stages that are planned in part: a first round has its lookup
    /// before it, and a complete stage its commit. With a round that fails there is none: the
    /// next pass plans again and records the failure. `completions`: the records that the batch
    /// adds, for the item hint of the planner.
    fn plans_after(
        &self,
        after: &mut JobState,
        completions: &[cache::CacheRecord],
        planner: &dyn Planner,
    ) -> Result<Vec<JobRecord>, CoordError> {
        // A paused or ended job plans nothing.
        if after.pause.is_some() || after.cancelled || after.ended {
            return Ok(Vec::new());
        }
        let settled: Vec<&parallaxcraft_jobs::StageState> =
            after.stages.iter().filter(|s| after.stage_may_run(s) && after.stage_settled(s)).collect();
        if settled.is_empty()
            || settled.iter().any(|s| s.complete || s.generation == 0)
            || !after.passed_on_ends().is_empty()
        {
            return Ok(Vec::new());
        }
        let mut bindings = std::borrow::Cow::Borrowed(&self.bindings);
        for record in completions {
            bindings.to_mut().apply(record);
        }
        let mut plans = Vec::with_capacity(settled.len());
        for stage in settled {
            let _plan = tracing::info_span!("coord.plan", step = stage.spec.id.as_str()).entered();
            let staging = self.export_staging(after.job, &stage.spec.id);
            match Self::plan_record(after, &stage.spec, planner, &bindings, None, staging.as_deref()) {
                Ok(plan) => plans.push(plan),
                Err(_) => return Ok(Vec::new()),
            }
        }
        for plan in &plans {
            after.apply(plan)?;
        }
        Ok(plans)
    }

    /// The grants that can follow a batch of ends or a plan round in the same durable step: what
    /// the next pass would grant on `after`, the state with the records applied. None when that
    /// pass has a step to do before its grants: a stage to plan or to commit, an end to pass on,
    /// a shortfall to check, the lookup of a task that may be a cache hit (`completions`: the
    /// records that the batch adds), or the remake of a released input or of a layer bound by
    /// its name. The pass then does it and grants.
    /// `stored`: the storage check passed on `after`; else a plan generation with no attempt yet
    /// gets no grant here.
    fn grants_after(
        &self,
        after: &JobState,
        completions: &[cache::CacheRecord],
        node: &str,
        executor: &dyn Executor,
        full: &Resources,
        stored: bool,
    ) -> Vec<JobRecord> {
        if after.stages.iter().any(|s| after.stage_may_run(s) && after.stage_settled(s))
            || !after.passed_on_ends().is_empty()
            || after.shortfall(full).is_some()
        {
            return Vec::new();
        }
        let (grants, _) = self.choose_grants(after, node, executor, full);
        let ready = grants.iter().all(|g| {
            let JobRecord::Grant { task, .. } = g else { return false };
            let Some(t) = after.tasks.get(task) else { return false };
            // The storage check comes before the first grant of a plan generation, and of a later
            // round of a stage that declares layers (the surface's blocks).
            let begun = stored
                || after.stage(&t.stage).is_some_and(|s| {
                    after.round_begun(s) || (after.generation_begun(s) && !self.declares_layers(after.job, s))
                });
            let inputs = after.bound_inputs(&t.spec);
            // A task that binds the name of a released layer goes through its lookup, which
            // makes the layer again before it may run.
            begun
                && !inputs.iter().any(|i| self.cleanup.released(after.job, i))
                && after.released_producers(&t.spec).is_empty()
                && !self.may_hit(after.job, t, &inputs, completions)
        });
        if ready { grants } else { Vec::new() }
    }

    /// Settles the ends of a batch in their order, as one after the other would: the report of
    /// each is decided on the state with the accepted ends before it, and the accepted records
    /// of the batch become durable together with their completion records and the grants that
    /// follow them (`next`: the node and the planner, when the job may grant), before any of
    /// them is acted on. An end that needs a step of its own (a storage block, a commit whose
    /// key is bound already) first makes the batch so far durable, then takes that step as a
    /// single end.
    fn settle_ends(
        &mut self,
        job: JobId,
        batch: Vec<parallaxcraft_jobs::Finished>,
        in_flight: &mut Vec<AttemptId>,
        executor: &dyn Executor,
        next: Option<(&str, &dyn Planner)>,
    ) -> Result<(), CoordError> {
        let mut pending: Vec<JobRecord> = Vec::new();
        // The state with the pending records applied (made for the first end after them).
        let mut after: Option<JobState> = None;
        // The task keys of the pending commits: a second commit of one of them waits for the
        // first one's completion record, as it would one after the other.
        let mut keys = std::collections::BTreeSet::new();
        for finished in batch {
            in_flight.retain(|a| *a != finished.attempt || finished.job != job);
            if finished.job != job {
                continue;
            }
            if let Some(usage) = finished.usage.clone() {
                let state = self.state(job)?;
                let attempt = state.attempts.get(&finished.attempt);
                let task = attempt.and_then(|a| state.tasks.get(&a.task));
                let class = attempt.zip(task).map(|(a, t)| {
                    speed::kind_class(&t.spec.kind, t.spec.profile_of(a.variant), a.device.as_deref())
                });
                let work = attempt.zip(task).map_or(0, |(a, t)| t.spec.work_size(a.variant));
                let stage = task.map(|t| t.stage.clone());
                match (&finished.end, class) {
                    // A committed end with its use gives the speed of its class.
                    (AttemptEnd::Committed { .. }, Some(class)) => {
                        self.timings.used_by_class(job, class, work, &usage);
                        self.measured_since = true;
                    }
                    // An end for memory gives only the memory its class needs: the floor of the
                    // reservations of the next runs (pxc-82zw).
                    (AttemptEnd::Resource { used: Some(_), .. }, Some(class)) => {
                        self.timings.memory_end_by_class(job, class, &usage);
                        self.checkpoint_due = true;
                    }
                    _ => {}
                }
                if let Some(stage) = stage
                    && !matches!(finished.end, AttemptEnd::Resource { used: Some(_), .. })
                {
                    self.timings.used(job, &stage, usage);
                }
            }
            // The view of a later end of the batch: the state with the pending records (a copy
            // only when an end follows accepted ones).
            if after.is_none() && !pending.is_empty() {
                let mut a = self.state(job)?.clone();
                for r in &pending {
                    a.apply(r)?;
                }
                after = Some(a);
            }
            let plain = {
                let view = match &after {
                    Some(a) => a,
                    None => self.state(job)?,
                };
                self.plain_end(view, &finished, &keys)
            };
            match plain {
                Some((records, key)) => {
                    keys.extend(key);
                    if let Some(a) = after.as_mut() {
                        for r in &records {
                            a.apply(r)?;
                        }
                    }
                    pending.extend(records);
                }
                None => {
                    self.flush_ends(
                        job,
                        std::mem::take(&mut pending),
                        after.take(),
                        in_flight,
                        executor,
                        None,
                    )?;
                    keys.clear();
                    self.settle_end(job, finished, in_flight, executor)?;
                }
            }
        }
        self.flush_ends(job, pending, after, in_flight, executor, next)
    }

    /// The records of an end that needs no step of its own, decided on `view`, with the task
    /// key of its commit: no records for an end that is not accepted; `None` for a storage
    /// block that the host may still repair, and for a commit whose key has an active binding
    /// (the commit step looks it up again) or is among the `pending` commits.
    fn plain_end(
        &self,
        view: &JobState,
        finished: &parallaxcraft_jobs::Finished,
        pending: &std::collections::BTreeSet<ContentHash>,
    ) -> Option<(Vec<JobRecord>, Option<ContentHash>)> {
        if matches!(finished.end, AttemptEnd::Blocked { reason: BlockReason::Storage, .. })
            && view.may_commit(finished.attempt).is_ok()
        {
            return None;
        }
        match view.report(finished.attempt, finished.end.clone()) {
            Report::Accept(records) => {
                let committed =
                    matches!(records.first(), Some(JobRecord::End { end: AttemptEnd::Committed { .. }, .. }));
                let key = if committed { self.commit_key(view, finished.attempt) } else { None };
                if key.is_some_and(|k| pending.contains(&k) || self.bindings.active(&k).is_some()) {
                    return None;
                }
                Some((records, key))
            }
            _ => Some((Vec::new(), None)),
        }
    }

    /// Makes the accepted records of ends durable with the completion records of their commits
    /// and, with `next` (the node and the planner), the later plan rounds and the grants that
    /// follow ([`Self::plans_after`], [`Self::grants_after`]), all in one step before the host
    /// acts on any of them; then stops the retired attempts that run and starts the granted
    /// ones. `after`: the state with the records applied, when it was made.
    fn flush_ends(
        &mut self,
        job: JobId,
        mut records: Vec<JobRecord>,
        after: Option<JobState>,
        in_flight: &mut Vec<AttemptId>,
        executor: &dyn Executor,
        next: Option<(&str, &dyn Planner)>,
    ) -> Result<(), CoordError> {
        if records.is_empty() {
            return Ok(());
        }
        let mut after = match after {
            Some(after) => after,
            None => {
                let mut after = self.state(job)?.clone();
                for r in &records {
                    after.apply(r)?;
                }
                after
            }
        };
        let retired: Vec<AttemptId> = records
            .iter()
            .filter_map(|r| match r {
                JobRecord::Retire { attempt, .. } => Some(*attempt),
                _ => None,
            })
            .collect();
        let completions = self.completion_records(records.iter().filter_map(|r| match r {
            JobRecord::End { attempt, end: AttemptEnd::Committed { .. }, .. } => Some((&after, *attempt)),
            _ => None,
        }));
        let full = executor.budget().unwrap_or(Resources::UNLIMITED);
        let grants = match next {
            Some((node, planner)) => {
                records.extend(self.plans_after(&mut after, &completions, planner)?);
                self.grants_after(&after, &completions, node, executor, &full, false)
            }
            None => Vec::new(),
        };
        // The plans and the grants go in the step of the ends, under its one mark (grants with no
        // plan before them in the file of the ends). A stop before the completion records leaves
        // them to the next start, as before ([`Self::load`]), and the grants open attempts that
        // no worker got.
        records.extend(grants.iter().cloned());
        let mut files = RecordFile::of(records);
        files.push(RecordFile::Cache(completions));
        self.write_files(files)?;
        for a in retired.iter().filter(|a| in_flight.contains(a)) {
            executor.stop(job, *a);
        }
        self.start_granted(job, &grants, &full, in_flight, executor)
    }

    /// One end with the steps it needs: the repair of a storage block, the report, and the
    /// commit step that looks the key up again.
    fn settle_end(
        &mut self,
        job: JobId,
        finished: parallaxcraft_jobs::Finished,
        in_flight: &mut Vec<AttemptId>,
        executor: &dyn Executor,
    ) -> Result<(), CoordError> {
        let mut end = finished.end;
        // A storage error: damaged bytes at a name the task publishes go to quarantine and
        // the task runs again; else the host checks the task's inputs; a lost one is
        // repaired, and the task waits for it instead of pausing the job.
        if let AttemptEnd::Blocked { reason: BlockReason::Storage, damaged, .. } = &end
            && self.state(job)?.may_commit(finished.attempt).is_ok()
        {
            if let Some(freed) = match damaged {
                Some(name) => self.damaged_output(name)?,
                None => None,
            } {
                end = freed;
            } else if let Some((repairs, unavailable)) = self.lost_inputs(job, finished.attempt)? {
                self.write(repairs)?;
                end = unavailable;
            }
        }
        if let Report::Accept(records) = self.state(job)?.report(finished.attempt, end) {
            // The commit step looks the key up again.
            let records = self.settle_commit(job, finished.attempt, records)?;
            self.flush_ends(job, records, None, in_flight, executor, None)?;
        }
        Ok(())
    }

    fn state(&self, job: JobId) -> Result<&JobState, CoordError> {
        self.job(job)
    }

    /// Waits for the next end of an attempt of the run. Gives `TimedOut` early when a cancel
    /// or a pause is asked that the job does not have yet, so that the run writes it while
    /// the attempts run on. The observer sees the job every [`OBSERVE_EVERY`] meanwhile: the time
    /// left changes while one long task runs.
    fn wait_or_control(
        &mut self,
        job: JobId,
        executor: &dyn Executor,
        cancel: &AtomicBool,
        show_at: Option<std::time::Instant>,
    ) -> Result<Waited, CoordError> {
        let mut observed = std::time::Instant::now();
        loop {
            let waited = executor.wait_for(CONTROL_POLL);
            if waited != Waited::TimedOut {
                return Ok(waited);
            }
            if observed.elapsed() >= OBSERVE_EVERY {
                observed = std::time::Instant::now();
                self.notices += 1;
                self.observe(job);
            }
            // A wait that is due to be shown: the loop looks again and shows it.
            if show_at.is_some_and(|t| std::time::Instant::now() >= t) {
                return Ok(Waited::TimedOut);
            }
            let state = self.state(job)?;
            let cancel_asked = cancel.load(Ordering::Relaxed) && !state.cancelled;
            let pause_asked = self.pause_request.as_ref().is_some_and(|p| p.load(Ordering::SeqCst))
                && state.pause.is_none()
                && !state.cancelled
                && !state.ended;
            if cancel_asked || pause_asked {
                return Ok(Waited::TimedOut);
            }
        }
    }

    /// Planning rounds for the stages that can run and whose planned tasks have ended; with
    /// `granting`, each with the grants that can follow it.
    fn plan_ready_stages(
        &mut self,
        job: JobId,
        planner: &dyn Planner,
        mut granting: Option<Granting<'_>>,
    ) -> Result<(), CoordError> {
        let ready: Vec<StageSpec> = {
            let state = self.state(job)?;
            state
                .stages
                .iter()
                .filter(|s| state.stage_may_run(s) && !s.complete && state.stage_settled(s))
                .map(|s| s.spec.clone())
                .collect()
        };
        for spec in ready {
            self.timings.start(job, &spec.id);
            let first = self.state(job)?.stage(&spec.id).is_some_and(|s| s.generation == 0);
            let key = if first {
                match self.lookup(job, &spec, planner)? {
                    Lookup::Reused => continue,
                    Lookup::Miss(key) => key,
                    Lookup::Stopped => break,
                }
            } else {
                None
            };
            // An export step: its operation is open, with its intent durable, before its first
            // task, which writes at its staging name (plans/fv/jobs.md §4.6 "Export publication").
            if let Some((destination, replace)) = planner.export_output(self.state(job)?, &spec) {
                let dry = self.planning_only;
                match self.open_export(job, &spec.id, &destination, replace, dry)? {
                    export::Opened::Refused(reason) => {
                        let outcome = StageOutcome::NoValidSolution { reason };
                        self.write(vec![JobRecord::StageEnd { job, stage: spec.id.clone(), outcome }])?;
                        continue;
                    }
                    export::Opened::Staging(path) if dry => {
                        self.dry_staging.insert((job, spec.id.clone()), path);
                    }
                    export::Opened::Staging(_) => {}
                }
            }
            if self.plan_round(job, &spec, planner, key, granting.as_mut())? {
                break;
            }
        }
        Ok(())
    }

    /// The records of a shortfall `pause` (pxc-8rsu): where it names a task whose kind splits and
    /// the planner gives its parts for the node, the records that supersede the task with them
    /// ([`JobState::split`]); else the pause.
    fn split_or_pause(
        state: &JobState,
        pause: JobRecord,
        planner: &dyn Planner,
        full: &Resources,
    ) -> Vec<JobRecord> {
        let JobRecord::Pause { reason: PauseReason::ResourceShortfall, task: Some(id), .. } = &pause else {
            return vec![pause];
        };
        let parts = Self::parts_for(state, id, planner, full);
        let count = parts.len();
        let records = state.split(id, parts);
        if records.is_empty() {
            return vec![pause];
        }
        tracing::info!(mark = "sched.split", task = id.as_str(), parts = count);
        records
    }

    /// The parts of the task `id` for a node with the budget `budget` ([`Planner::split`]); none
    /// where its kind does not split or it is its smallest unit.
    fn parts_for(state: &JobState, id: &TaskId, planner: &dyn Planner, budget: &Resources) -> Vec<TaskSpec> {
        let Some(task) = state.tasks.get(id).filter(|t| t.spec.splits) else { return Vec::new() };
        let Some(stage) = state.stage(&task.stage) else { return Vec::new() };
        planner.split(state, &stage.spec, &task.spec, budget).unwrap_or_default()
    }

    /// The records that put its parts in the place of the first ready task that waits for more
    /// than `free`, what a node with the budget `full` can give now (pxc-g952s: a task planned for
    /// the whole budget waits for memory that other programs hold, which may never come back).
    /// On unified memory the parts get the memory beside the GPU memory of the variant that
    /// waits. `None` when no such task waits, it cannot be cut, or a part would not fit `free`
    /// either: cutting it would gain nothing, and it waits.
    fn split_to_fit(
        state: &JobState,
        planner: &dyn Planner,
        free: &Resources,
        full: &Resources,
    ) -> Option<Vec<JobRecord>> {
        let (task, need) = state.splittable_wait(free, full)?;
        let id = &task.spec.id;
        let on_gpu = if free.unified { need.gpu_memory_held() } else { 0 };
        let room = Resources { memory: free.memory.saturating_sub(on_gpu), ..*free };
        let parts = Self::parts_for(state, id, planner, &room);
        // A part waits for the first of its variants that fits the node, as its task did.
        let fits = |p: &TaskSpec| {
            (0..p.variants)
                .map(|v| p.resources_on(v, full))
                .find(|r| r.fits(full))
                .is_some_and(|r| r.fits(free))
        };
        if !parts.iter().all(fits) {
            return None;
        }
        let count = parts.len();
        let records = state.split(id, parts);
        if records.is_empty() {
            return None;
        }
        eprintln!(
            "coordinator: {} waited for memory that other programs use: it runs as {count} smaller tasks",
            id.as_str()
        );
        tracing::info!(mark = "sched.split", task = id.as_str(), parts = count);
        Some(records)
    }

    /// The record of a stage that cannot plan, assemble, or be keyed.
    fn failure_record(job: JobId, stage: &str, failure: PlanFailure) -> JobRecord {
        match failure {
            PlanFailure::Invalid(reason) => JobRecord::StageEnd {
                job,
                stage: stage.into(),
                outcome: StageOutcome::NoValidSolution { reason },
            },
            PlanFailure::Unavailable(detail) => {
                JobRecord::Pause { job, reason: PauseReason::Storage, task: None, detail }
            }
            PlanFailure::Shortfall(detail) => {
                JobRecord::Pause { job, reason: PauseReason::ResourceShortfall, task: None, detail }
            }
        }
    }

    /// The record of one planning round of a stage on `state`; `key` goes on its first one.
    fn plan_record(
        state: &JobState,
        spec: &StageSpec,
        planner: &dyn Planner,
        bindings: &cache::Bindings,
        key: Option<ContentHash>,
        staging: Option<&std::path::Path>,
    ) -> Result<JobRecord, PlanFailure> {
        let (mut tasks, complete) = planner.plan(state, spec, bindings)?;
        // The tasks of an export step write at the staging name of its open operation: a part of
        // their keys, so an encoding of another operation is never a cache hit.
        if let Some(staging) = staging {
            let path = staging.to_str().ok_or_else(|| {
                PlanFailure::Invalid(format!("the staging path {} is not UTF-8", staging.display()))
            })?;
            for t in &mut tasks {
                t.params.insert(parallaxcraft_types::EXPORT_STAGING_PARAM.to_string(), path.to_string());
            }
        }
        Ok(JobRecord::StagePlan {
            job: state.job,
            stage: spec.id.clone(),
            generation: state.stage(&spec.id).map_or(1, |s| s.generation.max(1)),
            tasks,
            supersedes: vec![],
            complete,
            key,
            rebinds: None,
        })
    }

    /// One planning round of a stage; `key` goes on its first plan record. With `granting`, the
    /// grants that can follow ([`Self::grants_after`]) are in the durable step of the plan, and
    /// the worker gets their tasks once its mark is durable. True when the job paused.
    fn plan_round(
        &mut self,
        job: JobId,
        spec: &StageSpec,
        planner: &dyn Planner,
        key: Option<ContentHash>,
        granting: Option<&mut Granting<'_>>,
    ) -> Result<bool, CoordError> {
        let _plan = tracing::info_span!("coord.plan", step = spec.id.as_str()).entered();
        let staging = self.export_staging(job, &spec.id).or_else(|| {
            // A plan with no write (the preflight) has no intent: the path it would have.
            self.planning_only.then(|| self.dry_staging.get(&(job, spec.id.clone())).cloned()).flatten()
        });
        let plan =
            match Self::plan_record(self.state(job)?, spec, planner, &self.bindings, key, staging.as_deref())
            {
                Ok(plan) => plan,
                Err(failure) => {
                    let record = Self::failure_record(job, &spec.id, failure);
                    let pause = matches!(record, JobRecord::Pause { .. });
                    self.write(vec![record])?;
                    return Ok(pause);
                }
            };
        let Some(granting) = granting else {
            self.write(vec![plan])?;
            return Ok(false);
        };
        let mut after = self.state(job)?.clone();
        after.apply(&plan)?;
        let full = granting.executor.budget().unwrap_or(Resources::UNLIMITED);
        // A later stage that cannot fit the node keeps the first grants back too (the main
        // pass then pauses with it).
        let short = Self::storage_check_on(self.free_space.as_ref(), &mut self.declared, &after, planner)
            .is_some()
            || after.memory_preflight(&full, |s| planner.least_memory(&after, &s.spec)).is_some();
        let grants = if short {
            Vec::new()
        } else {
            self.grants_after(&after, &[], granting.node, granting.executor, &full, true)
        };
        let mut records = vec![plan];
        records.extend(grants.iter().cloned());
        self.write(records)?;
        self.start_granted(job, &grants, &full, granting.in_flight, granting.executor)?;
        Ok(false)
    }

    /// The published results of other stages with this stage key, newest job first, each
    /// result once, named by the stage that computed it.
    fn candidates(&self, job: JobId, stage: &str, key: &ContentHash) -> Vec<(JobId, String, Candidate)> {
        let mut out: Vec<(JobId, String, Candidate)> = Vec::new();
        for state in self.jobs().rev() {
            for s in state.stages.iter().filter(|s| s.key.as_ref() == Some(key)) {
                if state.job == job && s.spec.id == stage {
                    continue;
                }
                let (Some(StageOutcome::Ok { published: Some(result) })
                | Some(StageOutcome::Partial { published: Some(result), .. })) = &s.end
                else {
                    continue;
                };
                if out.iter().any(|(_, _, c)| c.result == *result) {
                    continue;
                }
                let (from_job, from_stage) = match &s.reuse {
                    Some((job, stage)) => (*job, stage.clone()),
                    None => (state.job, s.spec.id.clone()),
                };
                let found = self.candidate(from_job, &from_stage, *result);
                out.push((from_job, from_stage, found));
            }
        }
        out
    }

    /// The published result of a stage as a reuse candidate.
    fn candidate(&self, _job: JobId, _stage: &str, result: ContentHash) -> Candidate {
        Candidate { result }
    }

    /// Stage reuse before the first plan round (plans/fv/jobs.md §4.3 "Stage reuse"): the
    /// stage key, the candidates with it, their checks outside the sequencer, and the `reuse`
    /// record of the first one that passes.
    fn lookup(&mut self, job: JobId, spec: &StageSpec, planner: &dyn Planner) -> Result<Lookup, CoordError> {
        let key = match planner.stage_key(self.state(job)?, spec) {
            Ok(Some(key)) => key,
            Ok(None) => return Ok(Lookup::Miss(None)),
            Err(failure) => {
                self.write(vec![Self::failure_record(job, &spec.id, failure)])?;
                return Ok(Lookup::Stopped);
            }
        };
        for (source_job, source_stage, candidate) in self.candidates(job, &spec.id, &key) {
            let found = match planner.reuse(self.state(job)?, spec, &candidate) {
                Ok(Reuse::Hit(found)) => found,
                Ok(Reuse::Miss { damaged }) => {
                    if self.quarantine_all(job, &damaged)? {
                        return Ok(Lookup::Stopped);
                    }
                    continue;
                }
                Err(PlanFailure::Invalid(_)) => continue,
                Err(failure) => {
                    self.write(vec![Self::failure_record(job, &spec.id, failure)])?;
                    return Ok(Lookup::Stopped);
                }
            };
            // The sequenced step: no hit after a cancel, a pause, or an end of the stage.
            let state = self.state(job)?;
            let open = state.stage(&spec.id).is_some_and(|s| s.generation == 0 && s.end.is_none());
            if state.cancelled || state.ended || state.pause.is_some() || !open {
                return Ok(Lookup::Stopped);
            }
            self.write(vec![JobRecord::Reuse {
                job,
                stage: spec.id.clone(),
                key,
                source_job,
                source_stage,
                result: candidate.result,
                payloads: found.payloads,
            }])?;
            return Ok(Lookup::Reused);
        }
        Ok(Lookup::Miss(Some(key)))
    }

    /// How many stages of the job have their end.
    fn ended_stages(&self, job: JobId) -> Result<usize, CoordError> {
        Ok(self.state(job)?.stages.iter().filter(|s| s.end.is_some()).count())
    }

    /// The product commit protocol for each stage whose tasks have their ends.
    fn commit_done_stages(&mut self, job: JobId, planner: &dyn Planner) -> Result<(), CoordError> {
        let done: Vec<StageSpec> = {
            let state = self.state(job)?;
            state
                .stages
                .iter()
                .filter(|s| state.stage_may_run(s) && state.stage_done(s))
                .map(|s| s.spec.clone())
                .collect()
        };
        for spec in done {
            self.timings.start(job, &spec.id);
            let _commit = tracing::info_span!("coord.commit", step = spec.id.as_str()).entered();
            // Step 1, the long checks, before the sequenced step. For a reuse record: the
            // record and its payloads again.
            let reuse = self
                .state(job)?
                .stage(&spec.id)
                .and_then(|s| s.reuse.as_ref().map(|r| (self.candidate(r.job, &r.stage, r.result), s.key)));
            let checked = match reuse {
                None => planner.assemble(self.state(job)?, &spec),
                Some((found, key)) => match planner.reuse(self.state(job)?, &spec, &found) {
                    Ok(Reuse::Hit(found)) => Ok(found.result),
                    Err(failure @ (PlanFailure::Unavailable(_) | PlanFailure::Shortfall(_))) => Err(failure),
                    miss @ (Ok(Reuse::Miss { .. }) | Err(PlanFailure::Invalid(_))) => {
                        // The reused result failed its re-check: old evidence never
                        // publishes; the stage computes.
                        if let Ok(Reuse::Miss { damaged }) = miss
                            && self.quarantine_all(job, &damaged)?
                        {
                            return Ok(());
                        }
                        if self.plan_round(job, &spec, planner, key, None)? {
                            return Ok(());
                        }
                        continue;
                    }
                },
            };
            let generation = self.state(job)?.stage(&spec.id).map(|s| s.generation);
            // The sequenced step checks the job state again.
            let state = self.state(job)?;
            if state.cancelled || state.ended || state.stage(&spec.id).map(|s| s.generation) != generation {
                continue;
            }
            let outcome = match checked {
                Err(failure @ (PlanFailure::Unavailable(_) | PlanFailure::Shortfall(_))) => {
                    self.write(vec![Self::failure_record(job, &spec.id, failure)])?;
                    return Ok(());
                }
                Err(PlanFailure::Invalid(reason)) | Ok(StageResult::NoValidSolution { reason }) => {
                    StageOutcome::NoValidSolution { reason }
                }
                Ok(StageResult::Export { files, limits }) => {
                    match self.publish_export(job, &spec.id, &files, &limits)? {
                        Exported::Published(outcome) => outcome,
                        Exported::Refused(reason) => StageOutcome::NoValidSolution { reason },
                        Exported::Paused(reason, detail) => {
                            self.write(vec![JobRecord::Pause { job, reason, task: None, detail }])?;
                            return Ok(());
                        }
                        Exported::Open => {
                            return Err(CoordError::Record(format!("the export of {} stayed open", spec.id)));
                        }
                    }
                }
                Ok(result) => match self.publish(job, &spec.id, result)? {
                    Ok(outcome) => outcome,
                    Err(reason) => StageOutcome::NoValidSolution { reason },
                },
            };
            // Step 5: the "stage done" decision; an export of the step that published nothing ends.
            self.write(vec![JobRecord::StageEnd { job, stage: spec.id.clone(), outcome }])?;
            self.discard_unstaged(job, false)?;
        }
        Ok(())
    }

    /// Steps 2 to 4 for a product or a state result: the new revision and the one head record
    /// that publishes it (an export is published by `publish_export`).
    fn publish(
        &mut self,
        job: JobId,
        stage: &str,
        result: StageResult,
    ) -> Result<Result<StageOutcome, String>, CoordError> {
        let _publish = tracing::info_span!("coord.publish", step = stage).entered();
        let commit = format!("{job}/{stage}");
        let (published, partial, limits) = match &result {
            StageResult::Product { header, partial, limits, .. } => (*header, *partial, limits.clone()),
            StageResult::State { value, .. } => (*value, false, vec![]),
            StageResult::Export { .. } => {
                return Ok(Err("an export has no head record".to_string()));
            }
            StageResult::NoValidSolution { reason } => return Ok(Err(reason.clone())),
        };
        {
            let (head_hash, head) = self.project.current_head()?;
            let pinned = self.project.read_revision(&self.state(job)?.revision)?;
            let mut revision = head.child(head_hash, &format!("job {job} stage {stage}"));
            let mut decision = Decision {
                job,
                stage: stage.into(),
                commit,
                result: published,
                product_id: None,
                current: false,
            };
            let target = revision.block_mut(1);
            let changed = match (&result, target) {
                (StageResult::Product { kind, header, .. }, Some(block)) => {
                    // The result of the newest request is current; an older job's product is
                    // kept, not current. So is the product of a job requested before an
                    // explicit user choice of the current product of its kind: the head then
                    // holds another choice than the job's pinned revision (plans/plan.md §3.4).
                    let chosen_since =
                        pinned.block(1).and_then(|b| b.chosen.get(kind)) != block.chosen.get(kind);
                    let newer = chosen_since
                        || block.products.iter().any(|p| p.kind == *kind && p.current && p.job > job.0);
                    for p in block.products.iter_mut().filter(|p| p.kind == *kind && p.current && !newer) {
                        p.current = false;
                    }
                    let id =
                        head.blocks.iter().flat_map(|b| &b.products).map(|p| p.id).max().unwrap_or(0) + 1;
                    block.products.push(ProductEntry {
                        id,
                        kind: kind.clone(),
                        scope: "block".into(),
                        header: *header,
                        current: !newer,
                        out_of_date: None,
                        job: job.0,
                    });
                    decision.product_id = Some(id.to_string());
                    decision.current = !newer;
                    true
                }
                (StageResult::State { kind, value }, Some(block)) => {
                    // A newer request or edit that changed the state keeps it current; the
                    // result stays bound to the job only.
                    let unchanged = pinned.block(1).and_then(|b| b.state.get(kind)) == block.state.get(kind);
                    if unchanged {
                        block.state.insert(kind.clone(), StateEntry { value: *value, job: job.0 });
                        decision.current = true;
                    }
                    unchanged
                }
                _ => false,
            };
            // The target is gone or the state was edited: the job result only, no revision.
            let revision = if changed {
                self.step("revision")?;
                Some(self.project.write_revision(&revision)?)
            } else {
                None
            };
            let decision = toml::Value::try_from(&decision).map_err(record_error)?;
            let decision = match decision {
                toml::Value::Table(t) => t,
                _ => return Err(CoordError::Record("the decision is not a table".into())),
            };
            // Step 4, the moment of publication.
            self.step("head")?;
            self.project.append(&Stream::Heads, &[HeadRecord { revision, decision }])?;
        }
        Ok(Ok(if partial {
            StageOutcome::Partial { published: Some(published), limits }
        } else {
            StageOutcome::Ok { published: Some(published) }
        }))
    }
}
