//! The records of a job (plans/fv/jobs.md §4.6 "Job decisions", "Job creation", "Attempt
//! ledger"; §4.3 "Frozen stage plan"). Each record is written once, in a batch, by the project
//! sequencer (docs/project-format.md); the state of a job is the fold of its records in the
//! project-wide order ([`crate::JobState::apply`]).
//!
//! Where the records go: [`JobRecord::part`]. Every record names its job, so a record file
//! read alone says what it is about.

use std::collections::BTreeMap;
use std::fmt;

use parallaxcraft_types::{ChainStatus, ContentHash, ItemResult, ItemSpec, KeepRule, Resources};
use serde::{Deserialize, Serialize};

/// A job id: a project-wide number, given in order (a decimal string in records and folder
/// names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JobId(#[serde(with = "parallaxcraft_types::u64_text")] pub u64);

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// An attempt id: a number for each job, given in grant order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AttemptId(#[serde(with = "parallaxcraft_types::u64_text")] pub u64);

impl fmt::Display for AttemptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The id of a logical task in its job: `[a-z0-9._-]` parts joined by `/`, at most 128 bytes
/// (for example `ingest/read-3`, or `ingest/read-3-1` for a half of a split). Its text is
/// shared: a copy of a job state copies the ids of its tasks without their bytes (pxc-tpdp).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TaskId(std::sync::Arc<str>);

impl TaskId {
    /// A task id, checked.
    pub fn new(text: &str) -> Result<Self, String> {
        let part_ok = |p: &str| {
            !p.is_empty()
                && p.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
        };
        if text.len() <= 128 && text.split('/').all(part_ok) {
            Ok(Self(text.into()))
        } else {
            Err(format!("not a valid task id: {:?}", text.chars().take(140).collect::<String>()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TaskId {
    type Error = String;
    fn try_from(text: String) -> Result<Self, String> {
        Self::new(&text)
    }
}

impl From<TaskId> for String {
    fn from(id: TaskId) -> String {
        id.0.to_string()
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A stage of a job: one step of the request that runs tasks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageSpec {
    /// The step id of the request (unique in the job).
    pub id: String,
    /// The stage kind (`c01.ingest`, `stub.c02`, ...): the engine's, opaque here.
    pub kind: String,
    /// The stages whose results this stage reads.
    #[serde(default)]
    pub after: Vec<String>,
}

/// What the job does after a stage ends with no usable result (plans/plan.md §4.3 "Pipeline
/// failure policy").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailurePolicy {
    /// No new stage starts after a terminal end.
    #[default]
    Stop,
    /// Stages that do not depend on the failed one go on.
    Continue,
}

/// A logical task of a frozen stage plan (plans/plan.md §4.3, the task descriptor).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSpec {
    pub id: TaskId,
    /// The task kind, compiled into the binary (plans/fv/jobs.md §4.2).
    pub kind: String,
    /// The version of the kind: its method, output checks, and the meaning of its inputs.
    pub kind_version: u32,
    /// A required task never ends with a skip; its exhaustion pauses the job.
    pub required: bool,
    /// The error codes that the kind declares as stable input errors: only these split a
    /// batch or skip a one-item task.
    #[serde(default)]
    pub input_errors: Vec<String>,
    /// The declared terminal outcome codes of the kind (`unrepresentable`): only these end the
    /// task, and its stage, with no output (plans/fv/jobs.md §4.6 "A declared terminal task
    /// outcome").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terminal_outcomes: Vec<String>,
    /// The reservation of each resource variant; empty: the default reservation for each
    /// (plans/fv/jobs.md §4.7).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resources: Vec<Resources>,
    /// The items that the task owns (image ids, file paths, pairs).
    #[serde(default)]
    pub items: Vec<String>,
    /// Of a batch whose kind declares its items independent computations (plans/fv/jobs.md §4.3
    /// "Item keys inside batches"): the key material of each of `items`, in the same order. Each
    /// item then has its own key and result; empty: the task has only its task key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub item_specs: Vec<ItemSpec>,
    /// Input artifacts bound at plan time.
    #[serde(default)]
    pub inputs: Vec<ContentHash>,
    /// Tasks of the same job whose outputs this task reads (bound at grant time, in order).
    #[serde(default)]
    pub after: Vec<TaskId>,
    /// Items of batches of the same job whose outputs this task reads, bound at grant time after
    /// the outputs of `after`, in order: the item's own output, never the batch's manifest, so the
    /// task's key does not change with another batch membership.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after_items: Vec<ItemRef>,
    /// The keep rule of the kind's outputs (plans/fv/jobs.md §4.5 "Lifetime and clean-up"): not
    /// part of the task key.
    #[serde(default, skip_serializing_if = "KeepRule::is_cache")]
    pub keep: KeepRule,
    /// Typed parameters in canonical text form, with defaults written out.
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    /// The hash of the values that the kind computes with and that no parameter names
    /// (`TaskKind::method` of the pipeline): a part of the task key and of each item key, so a
    /// changed default never binds an old result. `None`: the kind declares none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<ContentHash>,
    /// The number of resource variants of the kind (the finite list of plans/fv/jobs.md §4.3
    /// "Retry budget"); variant 0 is the first.
    #[serde(default = "one")]
    pub variants: u32,
    /// The execution profile of each variant in the key text of
    /// `parallaxcraft_gpu::ExecutionProfile::key` (`gpu:gpu`, `cpu`); empty, or a variant past
    /// its end: `cpu` (plans/speed.md §S3 "Variants and keys").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<String>,
    /// The task that this one replaces in part (a half of a split batch).
    #[serde(default)]
    pub replaces: Option<TaskId>,
    /// The superseded task that this one computes again, whole, under a new id in a new plan
    /// generation (plans/fv/jobs.md §4.5 rule 5): the repair of an unavailable result, or a
    /// consumer whose input binding changed. The stage package sees it under the name of the
    /// first task of the line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redo_of: Option<TaskId>,
    /// A segment of a chain (plans/fv/jobs.md §4.3 "A chain in the frozen plan"); `None` for
    /// an ordinary task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment: Option<Segment>,
    /// A task of a stage that lists or reads the source folders (ingest): not a pure
    /// computation, since the live files are not pinned by any key. It adds no cache entry
    /// (plans/plan.md §4.3 "Cache key").
    #[serde(default, skip_serializing_if = "is_false")]
    pub reads_sources: bool,
    /// Its kind can cut it into smaller tasks of the same result (pxc-8rsu; the pipeline's
    /// `TaskKind::split`): where no variant fits the node, or a variant ended for memory again
    /// with the larger reservation, the host supersedes it with its parts in a new plan
    /// generation ([`crate::JobState::split`]) instead of pausing the job.
    #[serde(default, skip_serializing_if = "is_false")]
    pub splits: bool,
    /// The time of the task on a CPU variant over its time on the GPU variant, in thousandths,
    /// as its kind declares it (the pipeline's `TaskKind::cpu_per_gpu`; 0: none): the speed
    /// rule's first estimate of a variant that is not measured yet, from the measured one
    /// ([`crate::JobState::cpu_instead`]), which never takes a CPU variant declared slower than
    /// [`crate::CPU_STANDS_IN_MILLI`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cpu_per_gpu_milli: u32,
    /// The work of the task on a CPU variant and on a GPU variant, each in a unit of its own (the
    /// pipeline's `TaskKind::work`; 0: none, its items count): what the measured times of its
    /// classes scale by ([`TaskSpec::work_size`]).
    #[serde(default, skip_serializing_if = "is_no_work")]
    pub cpu_work: u64,
    #[serde(default, skip_serializing_if = "is_no_work")]
    pub gpu_work: u64,
}

impl TaskSpec {
    /// The work size of the task on `variant`: what the speed history measures the class of the
    /// variant per, and scales its times by (plans/fv/jobs.md §4.7): the work its kind gives
    /// ([`TaskSpec::cpu_work`], [`TaskSpec::gpu_work`]), else its items, at least 1.
    pub fn work_size(&self, variant: u32) -> u64 {
        let work = if self.profile_of(variant) == CPU_PROFILE { self.cpu_work } else { self.gpu_work };
        if work > 0 { work } else { (self.items.len() as u64).max(1) }
    }

    /// Whether `code` is a stable item error of this task (plans/fv/jobs.md §4.3 "Item keys
    /// inside batches"): an error its kind declares an outcome of the immutable inputs, of a
    /// kind whose tasks may be skipped. Such an item result is committed and reused; any other
    /// item error fails the batch.
    pub fn stable_item_error(&self, code: &str) -> bool {
        !self.required && self.segment.is_none() && self.input_errors.iter().any(|c| c == code)
    }

    /// The inputs that an item spec of this task can name: the plan-time inputs, then the items
    /// of other batches that the task reads. A task that also reads whole tasks binds their
    /// outputs between the two, so many that the plan does not know: its items name only
    /// plan-time inputs.
    pub fn item_input_count(&self) -> usize {
        self.inputs.len() + if self.after.is_empty() { self.after_items.len() } else { 0 }
    }

    /// The reservation of an attempt with `variant`.
    pub fn resources_of(&self, variant: u32) -> Resources {
        usize::try_from(variant)
            .ok()
            .and_then(|v| self.resources.get(v))
            .copied()
            .unwrap_or(Resources::TASK_DEFAULT)
    }

    /// The reservation of an attempt with `variant` on a node with the budget `full`. The CPU
    /// slots of a kind are the most threads it can use (plans/fv/platform.md §3.10 rule 4):
    /// every kernel of the MVP gives the same bytes at any thread count, so a request above
    /// the node's CPU budget runs with the whole budget, never a shortfall, and a grant may give
    /// fewer ([`least_cpu`]). (A kind whose bytes depend on its thread count would need its
    /// fixed count kept here and in [`least_cpu`]; there is none.)
    pub fn resources_on(&self, variant: u32, full: &Resources) -> Resources {
        let mut need = self.resources_of(variant);
        need.cpu = need.cpu.min(full.cpu.max(1));
        need
    }

    /// The execution profile of `variant` ([`TaskSpec::profiles`]).
    pub fn profile_of(&self, variant: u32) -> &str {
        usize::try_from(variant).ok().and_then(|v| self.profiles.get(v)).map_or(CPU_PROFILE, String::as_str)
    }

    /// The place of `variant` among the variants of its profile, from 0: the variant number
    /// in the task key. The CPU variants of a task with a GPU variant first are numbered as
    /// in a task without one, so their keys are the keys of a run with the GPU off.
    pub fn profile_index(&self, variant: u32) -> u32 {
        let profile = self.profile_of(variant);
        let same = (0..variant).filter(|v| self.profile_of(*v) == profile).count();
        u32::try_from(same).unwrap_or(u32::MAX)
    }
}

/// The execution profile of a CPU variant ([`TaskSpec::profiles`]).
pub const CPU_PROFILE: &str = "cpu";

/// The share of the node's CPU budget that a task may start with when fewer of the slots it
/// declares are free: a quarter (plans/fv/platform.md §3.10 rule 4, pxc-0qk1).
pub const LEAST_CPU_SHARE: u32 = 4;

/// [`LEAST_CPU_SHARE`] of a node with the CPU budget `node_cpu`, at least one slot: the least of
/// a task that declares more ([`least_cpu`]), and the slots a stage that runs keeps for itself
/// against the grants of the other stages beyond their least (pxc-mve9).
pub fn least_share(node_cpu: u32) -> u32 {
    (node_cpu / LEAST_CPU_SHARE).max(1)
}

/// The fewest CPU slots that an attempt reserving `need` (its declaration on the node,
/// [`TaskSpec::resources_on`]) starts with on a node with the CPU budget `node_cpu`: all of them
/// up to [`LEAST_CPU_SHARE`] of the node, else that share. Its grant gets more free slots up to
/// its declaration, as many as the other stages that run leave it, and its runner's thread pool
/// is sized to the grant: no kind's bytes depend on its thread count, so a task that declares the
/// whole node does not wait for the whole node while other work holds a part of it (the platform
/// audit, pxc-srrt: C8 waited 65 s of a 213 s run behind C6 tasks that declared every slot and
/// kept 2-3 cores busy).
pub fn least_cpu(need: &Resources, node_cpu: u32) -> u32 {
    need.cpu.min(least_share(node_cpu))
}

/// One item of a batch of the job that a task reads ([`TaskSpec::after_items`]).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemRef {
    /// The batch as the stage planned it (a part of a split or a repair of it holds the item
    /// later).
    pub task: TaskId,
    pub item: String,
}

fn one() -> u32 {
    1
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

fn is_no_work(value: &u64) -> bool {
    *value == 0
}

/// The place of a segment task in its chain. Segment k has the stable identity (chain, k) and
/// reads the committed state of segment k − 1 (bound after its other inputs). The stage plan
/// names segment 1 with the chain; segment k + 1 is added only after segment k committed with
/// `continue` ([`JobRecord::SegmentAdded`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segment {
    /// The chain identity: the local name that the stage package gave it.
    pub chain: String,
    /// The index k of the segment, from 1.
    pub index: u32,
    /// The fixed maximum length of the chain: segment `max` must end with `done`.
    pub max: u32,
}

/// A class of resource error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceClass {
    /// Out of memory for the task: the next variant.
    TaskSized,
    /// Device lost, runner hung, runner ended by the system: the same variant again, up to a
    /// limit.
    NodeSide,
}

/// Why an attempt ended with no result and no error of its own (the storage, access, and
/// source rows of the failure table, plans/fv/jobs.md §4.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockReason {
    /// The source bytes differ from the pinned hash.
    SourceChanged,
    /// A listed source file is gone or cannot be read.
    SourceUnreadable,
    /// A storage failure (also disk full).
    Storage,
    /// An access refusal on a reachable root.
    Access,
    /// The host confirmed an input of the task absent or damaged and plans its repair (plans/fv/
    /// jobs.md §4.5 rule 5): the task waits for the repaired input; no pause, no budget.
    InputUnavailable,
    /// The host confirmed damaged bytes at a name that the task publishes (the store never
    /// replaces them, rule 2) and moved them to quarantine (rule 5): the task runs again under
    /// the freed name; no pause, no budget.
    DamagedOutput,
}

/// The statistics of a committed attempt (plans/speed.md §S3 "Check, self-test, report", §S4
/// "Visibility and colour sampling": the share of close queries is reported): counters by name,
/// `<family>.<counter>` (`visibility.rays.queries`). They ride beside the attempt's output, never
/// in its bytes, so a result stays the same on every device; no key covers them. The run report
/// sums them per stage over the committing attempts.
pub type TaskStats = BTreeMap<String, u64>;

/// The terminal outcome of one attempt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "end", rename_all = "snake_case", deny_unknown_fields)]
pub enum AttemptEnd {
    /// The task result: its checked output artifact, and for a segment the chain status that
    /// its output state carries.
    Committed {
        output: ContentHash,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        chain: Option<ChainStatus>,
        /// The statistics of the attempt ([`TaskStats`]): beside its result, never in it.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        stats: TaskStats,
        /// Of a batch with item specs: the result of each item, in the order of its items, as
        /// its output (the committed item manifest) holds them.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        items: Vec<ItemResult>,
    },
    /// A task error with its code (counted in the retry budget).
    Error {
        code: String,
        #[serde(default)]
        detail: String,
    },
    /// A resource error (never counted in the error budget), with the error's text (empty when
    /// it has none), so a report names what refused the task.
    Resource {
        class: ResourceClass,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        detail: String,
        /// Of a runner that its worker or the system ended for memory (a task-sized end): the
        /// memory the task held then, above what its runner held at the task's start (bytes).
        /// The next attempt of the variant reserves more by it ([`crate::JobState::resources_of_attempt`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        used: Option<u64>,
    },
    /// Ended by a storage, access, or source row: never an item result, no budget. With
    /// `input_unavailable`, the host confirmed an input lost and repairs it: no pause.
    Blocked {
        reason: BlockReason,
        #[serde(default)]
        detail: String,
        /// A name that the task could not publish because its existing bytes failed their
        /// check (plans/fv/jobs.md §4.5 rule 2: reported, never replaced by the writer); the
        /// host confirms the damage before it acts on it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        damaged: Option<ContentHash>,
    },
    /// The worker gave the task back.
    Released,
    /// The worker gave the grant back before the task started: its reservation does not fit
    /// the free resources of the workstation now (the resource, the amount asked for, and the
    /// amount free). Not counted (plans/fv/jobs.md §4.7).
    NoFit { detail: String },
    /// A declared terminal task outcome (an export format limit): no output, no retry.
    Unrepresentable { reason: String },
}

/// Why a job is paused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PauseReason {
    /// The user paused it.
    User,
    /// A task used its error budget with an error that allows no skip.
    TaskFailed,
    /// The resource variants of a task ended.
    ResourceExhausted,
    /// Source bytes differ from the pinned hash.
    SourceChanged,
    /// A source file is gone or cannot be read.
    SourceUnreadable,
    /// A storage failure.
    Storage,
    /// An access refusal.
    Access,
    /// The lost attempts of a task reached their limit (worker or connection trouble).
    LostAttemptBudgetExhausted,
    /// An export cannot go on with the files it finds (a state that recovery cannot explain,
    /// a staged object or backup that changed or became a protected path): every file is kept
    /// and the result names them.
    Export,
    /// A planned task cannot fit the full CPU, memory, or scratch budget of the node: the job
    /// pauses before any grant of the stage, with the shortfall.
    ResourceShortfall,
    /// A result that the job needs is unavailable and only bytes with its hash restore it (a
    /// pinned or published product, plans/fv/jobs.md §4.5 rule 5), or a repair gave another
    /// hash where a published product cannot change. The detail names the artifact.
    Unavailable,
    /// The store holds a version of a needed artifact that this build does not know: a typed
    /// error, never a repair (plans/fv/platform.md §3.4 "Integrity outcomes").
    UnsupportedVersion,
}

impl From<BlockReason> for PauseReason {
    fn from(r: BlockReason) -> Self {
        match r {
            BlockReason::SourceChanged => PauseReason::SourceChanged,
            BlockReason::SourceUnreadable => PauseReason::SourceUnreadable,
            BlockReason::Storage => PauseReason::Storage,
            BlockReason::Access => PauseReason::Access,
            BlockReason::InputUnavailable => PauseReason::Unavailable,
            BlockReason::DamagedOutput => PauseReason::Storage,
        }
    }
}

/// The durable outcome of a stage (plans/plan.md §3.5, §4.3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageOutcome {
    /// Published complete.
    Ok {
        #[serde(default)]
        published: Option<ContentHash>,
    },
    /// Published with limits.
    Partial {
        #[serde(default)]
        published: Option<ContentHash>,
        #[serde(default)]
        limits: Vec<String>,
    },
    /// A valid end of the computation with no valid result: nothing published.
    NoValidSolution { reason: String },
    /// Not run: an upstream stage has no usable result.
    DependencyUnusable { upstream: String },
    /// Not run: the "stop" policy after a terminal end elsewhere.
    StoppedByPolicy,
}

impl StageOutcome {
    /// A later stage may read the result.
    pub fn usable(&self) -> bool {
        matches!(self, StageOutcome::Ok { .. } | StageOutcome::Partial { .. })
    }
}

/// One record of a job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case", deny_unknown_fields)]
pub enum JobRecord {
    /// The first decision of a job: binds the request and the pinned revision.
    Created {
        job: JobId,
        request_id: String,
        request_hash: ContentHash,
        revision: ContentHash,
        stages: Vec<StageSpec>,
        #[serde(default)]
        policy: FailurePolicy,
    },
    /// A frozen stage plan, or its growth (new tasks of the same generation), or a new
    /// generation that supersedes the tasks it names.
    StagePlan {
        job: JobId,
        stage: String,
        generation: u32,
        tasks: Vec<TaskSpec>,
        #[serde(default)]
        supersedes: Vec<TaskId>,
        /// No more tasks will be added to the stage (its planning has ended).
        complete: bool,
        /// The stage key (plans/plan.md §4.3 "Stage reuse"), on the first plan round of a
        /// stage that a later job may reuse; none for ingest, which never reuses.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<ContentHash>,
        /// The task that computed another again (`redo_of`) with another hash, whose consumers
        /// this generation rebinds: the rebinding is decided once, also on replay. A rebinding
        /// with nothing to supersede is a plan with no tasks.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rebinds: Option<TaskId>,
    },
    /// A stage reuse (plans/fv/jobs.md §4.3 "Stage reuse"): a checked result of an earlier
    /// stage with the same stage key takes the place of the plan; no task runs. It is the
    /// evidence of finished computation for the product commit protocol: the stage publishes
    /// `result` again for this job. A later `stage_plan` of the stage drops it (its re-check
    /// failed after a restart: the stage computes).
    Reuse {
        job: JobId,
        stage: String,
        key: ContentHash,
        /// The job and step of the reused stage result.
        source_job: JobId,
        source_stage: String,
        /// The published product header, state value, or export result.
        result: ContentHash,
        /// The payloads (an export's files) that were checked with it.
        #[serde(default)]
        payloads: Vec<ContentHash>,
    },
    /// The addition of segment k + 1 after segment k (`after`) committed with `continue`
    /// (its completion: `attempt`, none for a cache hit). One task of the active plan
    /// generation: not a new generation; nothing is superseded.
    SegmentAdded {
        job: JobId,
        stage: String,
        after: TaskId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attempt: Option<AttemptId>,
        task: Box<TaskSpec>,
    },
    /// An attempt grant: durable before the worker gets the task.
    Grant {
        job: JobId,
        attempt: AttemptId,
        task: TaskId,
        generation: u32,
        variant: u32,
        node: String,
        /// The CPU slots granted: the attempt's thread count, between the least of its
        /// declaration and the declaration ([`least_cpu`]).
        cpu: u32,
        /// Of a GPU variant: the device of the run that granted it, one line (plans/speed.md
        /// §S2 rule 3: the report names the device the stage ran on, also in another process).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        device: Option<String>,
    },
    /// A cache hit (plans/fv/jobs.md §4.3 "Lookup over variants"): the task's result is the
    /// checked output of the active binding of `key` (the completion or repair record of
    /// `source_job` and `source_attempt` in `cache/`), for `variant`. It closes the task and
    /// its other attempts like a commit, and adds no cache entry.
    Hit {
        job: JobId,
        task: TaskId,
        variant: u32,
        key: ContentHash,
        source_job: JobId,
        source_attempt: AttemptId,
        output: ContentHash,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        chain: Option<ChainStatus>,
        /// Of a batch with item specs: the item results of the source record.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        items: Vec<ItemResult>,
        /// The output of a released layer, bound by its name only: its bytes are gone and no
        /// one reads them, as every consumer of the task would be a hit (plans/fv/jobs.md §4.5
        /// "A released layer in a later job"). No check of the bytes was made.
        #[serde(default, skip_serializing_if = "is_false")]
        released: bool,
    },
    /// Item reuse (plans/fv/jobs.md §4.3 "Item keys inside batches"): the result of the one
    /// item of `task` is the checked result of the active item binding of `key`, an item of the
    /// committed batch of `source_job` and `source_attempt` (or of the repair that rebound the
    /// key). An output closes the task like a commit with that output; a declared stable item
    /// error closes it like a skip with its code. It adds no cache entry.
    ItemHit {
        job: JobId,
        task: TaskId,
        variant: u32,
        key: ContentHash,
        source_job: JobId,
        source_attempt: AttemptId,
        result: ItemResult,
        /// The output of a released layer, bound by its name only, as for [`JobRecord::Hit`].
        #[serde(default, skip_serializing_if = "is_false")]
        released: bool,
    },
    /// The lease ended with no report: an observation, not a retirement.
    Lost { job: JobId, attempt: AttemptId },
    /// The terminal outcome of an attempt.
    End { job: JobId, attempt: AttemptId, end: AttemptEnd },
    /// The attempt can no longer commit.
    Retire { job: JobId, attempt: AttemptId },
    /// The durable skip of a one-item task with a declared stable input error.
    Skip { job: JobId, task: TaskId, code: String },
    /// No new grants.
    Pause {
        job: JobId,
        reason: PauseReason,
        #[serde(default)]
        task: Option<TaskId>,
        #[serde(default)]
        detail: String,
    },
    /// The job runs again; each named task starts a new budget generation.
    Resume {
        job: JobId,
        #[serde(default)]
        tasks: Vec<TaskId>,
    },
    /// The job is cancelled: no later publication.
    Cancel { job: JobId },
    /// The end of a stage.
    StageEnd { job: JobId, stage: String, outcome: StageOutcome },
    /// The end of the job.
    JobEnd { job: JobId },
}

/// The folder of `jobs/<id>/` that holds a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordPart {
    /// `plans/`: stage plans.
    Plans,
    /// `attempts/`: the attempt ledger (grants, ends, retirements, skips).
    Attempts,
    /// `state/`: job decisions.
    State,
}

impl JobRecord {
    /// The job the record is about.
    pub fn job(&self) -> JobId {
        match self {
            JobRecord::Created { job, .. }
            | JobRecord::StagePlan { job, .. }
            | JobRecord::SegmentAdded { job, .. }
            | JobRecord::Reuse { job, .. }
            | JobRecord::Grant { job, .. }
            | JobRecord::Hit { job, .. }
            | JobRecord::ItemHit { job, .. }
            | JobRecord::Lost { job, .. }
            | JobRecord::End { job, .. }
            | JobRecord::Retire { job, .. }
            | JobRecord::Skip { job, .. }
            | JobRecord::Pause { job, .. }
            | JobRecord::Resume { job, .. }
            | JobRecord::Cancel { job }
            | JobRecord::StageEnd { job, .. }
            | JobRecord::JobEnd { job } => *job,
        }
    }

    /// The record's name (its `record` tag).
    pub fn name(&self) -> &'static str {
        match self {
            JobRecord::Created { .. } => "created",
            JobRecord::StagePlan { .. } => "stage_plan",
            JobRecord::SegmentAdded { .. } => "segment_added",
            JobRecord::Reuse { .. } => "reuse",
            JobRecord::Grant { .. } => "grant",
            JobRecord::Hit { .. } => "hit",
            JobRecord::ItemHit { .. } => "item_hit",
            JobRecord::Lost { .. } => "lost",
            JobRecord::End { .. } => "end",
            JobRecord::Retire { .. } => "retire",
            JobRecord::Skip { .. } => "skip",
            JobRecord::Pause { .. } => "pause",
            JobRecord::Resume { .. } => "resume",
            JobRecord::Cancel { .. } => "cancel",
            JobRecord::StageEnd { .. } => "stage_end",
            JobRecord::JobEnd { .. } => "job_end",
        }
    }

    /// Where the record is written.
    pub fn part(&self) -> RecordPart {
        match self {
            JobRecord::StagePlan { .. } | JobRecord::SegmentAdded { .. } | JobRecord::Reuse { .. } => {
                RecordPart::Plans
            }
            JobRecord::Grant { .. }
            | JobRecord::Hit { .. }
            | JobRecord::ItemHit { .. }
            | JobRecord::Lost { .. }
            | JobRecord::End { .. }
            | JobRecord::Retire { .. }
            | JobRecord::Skip { .. } => RecordPart::Attempts,
            JobRecord::Created { .. }
            | JobRecord::Pause { .. }
            | JobRecord::Resume { .. }
            | JobRecord::Cancel { .. }
            | JobRecord::StageEnd { .. }
            | JobRecord::JobEnd { .. } => RecordPart::State,
        }
    }
}
