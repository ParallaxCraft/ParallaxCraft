//! The state of one job: the fold of its records ([`JobState::apply`]), and the decisions
//! that the host takes on it. A decision is a list of records. The host makes them durable
//! (one batch: an attempt end and the decisions it requires are published together, so no
//! stop can fall between them) and only then applies them and acts. Replay applies the same
//! records and gives the same state (plans/fv/jobs.md §4.6 "Journal": the journal only makes
//! this fast).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use parallaxcraft_types::{ChainStatus, ContentHash, DeclaredStorage, ItemResult, KeepRule, Resources};

use crate::record::{
    AttemptEnd, AttemptId, BlockReason, CPU_PROFILE, FailurePolicy, ItemRef, JobId, JobRecord, PauseReason,
    ResourceClass, Segment, StageOutcome, StageSpec, TaskId, TaskSpec, least_cpu, least_share,
};

/// The error code of a task result that breaks the contract of its kind (a segment output
/// with no chain status or with `continue` at the maximum length): an execution error under
/// the retry rules, never a declared input error.
pub const INVALID_RESULT: &str = "invalid_result";

/// Error ends of one variant in one budget generation before the task ends by its rule
/// (plans/plan.md §4.3: "a fixed number of tries"; Proposal).
pub const RETRY_LIMIT: usize = 3;

/// The most that a task may declare its CPU variant slower than its GPU variant
/// ([`TaskSpec::cpu_per_gpu_milli`]) for the speed rule to run it on the CPU while the GPU is
/// busy ([`JobState::cpu_instead`]; CR-025): 2.2 times, what the C5 filter declares. Measured
/// (pxc-j4u1): the grants of gopro-415's 182 C8 solve blocks replayed on their recorded times,
/// with no such limit the blocks of many leaves went to the CPU too and C8 ended 31 s later than
/// with no CPU variant (452 against 421 s at a 16 GiB node); with it 30 s earlier (391 s), and
/// 24 s at 32 GiB (240 against 264 s).
pub const CPU_STANDS_IN_MILLI: u32 = 2_200;
/// Node-side resource ends of one variant in one budget generation: the first run and 2 more
/// (plans/fv/jobs.md §4.3, Proposal).
pub const NODE_SIDE_LIMIT: usize = 3;
/// Task-sized resource ends of a GPU variant in one budget generation before the next variant:
/// the first run, with other GPU tasks in flight, and one more alone on the GPU
/// ([`JobState::resources_of_attempt`]). A GPU's free memory depends on what else holds it (a
/// unified-memory GPU shares it with the host), so a GPU task that ran out of memory beside
/// others gets the whole device once before it falls back to the CPU, which may take many
/// times as long (pxc-bojt: 29 times on a 24 MP set).
pub const GPU_TASK_SIZED_LIMIT: usize = 2;
/// Memory ends of one variant in one budget generation (a runner ended because it used more
/// memory than it reserved, [`AttemptEnd::Resource`] with `used`): the first run, and one more at
/// the larger reservation of [`JobState::resources_of_attempt`] (plans/fv/jobs.md §4.6 "Runner
/// stops": one try with more memory, then the next variant, else the amount that is needed).
pub const MEMORY_END_LIMIT: usize = 2;
/// Lost observations of one logical task in one budget generation (plans/fv/jobs.md §4.6,
/// Proposal).
pub const LOST_LIMIT: usize = 5;

/// A record that does not fit the state: the recovery set is not a valid history.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("job {job}: {detail}")]
pub struct StateError {
    pub job: JobId,
    pub detail: String,
}

/// Why a report cannot commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    UnknownAttempt,
    /// The attempt was retired (by a cancel, a split, a skip, or a resume).
    Retired,
    /// The attempt has another recorded end.
    AlreadyEnded(AttemptEnd),
    /// Another attempt committed the task, or the task has a terminal end.
    TaskClosed,
    /// A newer plan generation replaced the task.
    Superseded,
    JobCancelled,
    JobEnded,
    /// The stage has a durable end.
    StageEnded,
}

/// The answer to an attempt report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Report {
    /// Make these records durable (one batch), then apply them.
    Accept(Vec<JobRecord>),
    /// The same report was accepted before: its stored answer; nothing changes.
    Stored(AttemptEnd),
    /// Nothing is recorded; the result cannot commit.
    Refused(Refusal),
}

/// A pause of the job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pause {
    pub reason: PauseReason,
    pub task: Option<TaskId>,
    pub detail: String,
}

/// One stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageState {
    pub spec: StageSpec,
    /// The newest plan generation (0: not planned).
    pub generation: u32,
    /// Every task the stage planned, in plan order (also superseded ones). Shared: a copy of
    /// the job state copies none of a large stage's ids until a plan round adds to it.
    pub tasks: Arc<Vec<TaskId>>,
    /// The active tasks with no end, by their place in [`Self::tasks`] (plan order): the
    /// index that [`JobState::apply`] keeps, so that the scans of a coordinator pass cost the
    /// open work and not the job (pxc-tpdp: 145k C2 tasks of which a few hundred open took
    /// ~1 s a pass).
    pub open: BTreeMap<usize, TaskId>,
    /// The segment tasks of the stage, in plan order (also superseded ones): the chains whose
    /// next segment may be due.
    pub segments: Vec<TaskId>,
    /// The newest plan generation of the stage that a task of has had a grant (0: none).
    pub granted_generation: u32,
    /// How many tasks the stage had planned at its last grant: the tasks after them are of a
    /// plan round that has had no grant yet (its storage check, [`JobState::storage_shortfall`]).
    pub granted_tasks: usize,
    /// Planning has ended: no task will be added.
    pub complete: bool,
    pub end: Option<StageOutcome>,
    /// The stage key, from the first plan round or the reuse record.
    pub key: Option<ContentHash>,
    /// The stage result that this stage reuses (no task runs).
    pub reuse: Option<Reused>,
}

/// The reused result of a stage (the `reuse` record).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reused {
    /// The job and step that computed it.
    pub job: JobId,
    pub stage: String,
    /// The published product header, state value, or export result (the hash of a single
    /// file, or of the file list of an output folder).
    pub result: ContentHash,
    /// The payloads (an export's files) that were checked with it.
    pub payloads: Vec<ContentHash>,
}

/// The one result of a logical task: the commit of an attempt, or a cache hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Commit {
    /// The committed attempt; `None` for a cache hit (the `hit` record).
    pub attempt: Option<AttemptId>,
    /// The variant (execution profile) of the result.
    pub variant: u32,
    pub output: ContentHash,
    /// A hit that binds the name of a released layer only (plans/fv/jobs.md §4.5 "A released
    /// layer in a later job"): no bytes are there; a consumer that would read them gets the task
    /// made again first ([`JobState::released_producers`]).
    pub released: bool,
}

/// The result that the lookup of a released layer takes an open task to give
/// ([`JobState::predicted_inputs`]): its output (none for a skip), and the result of each of its
/// items.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Named {
    pub output: Option<ContentHash>,
    pub items: Vec<ItemResult>,
}

/// One logical task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskState {
    pub spec: TaskSpec,
    pub stage: String,
    /// The place of the task in its stage's [`StageState::tasks`].
    pub place: usize,
    pub generation: u32,
    pub superseded: bool,
    /// The one result.
    pub commit: Option<Commit>,
    /// The chain status of a committed segment.
    pub status: Option<ChainStatus>,
    /// The durable skip, with its code.
    pub skip: Option<String>,
    /// A declared terminal task outcome (`unrepresentable`), with its reason.
    pub terminal: Option<String>,
    /// The budget generation (a resume that names the task starts a new one).
    pub budget: u32,
    /// A task with `redo_of` whose consumers were rebound to its result (a `stage_plan` with
    /// `rebinds`).
    pub rebound: bool,
    /// The attempts of the task, in grant order: an index of [`JobState::attempts`] that
    /// [`JobState::apply`] keeps, so that a decision about one task never scans every attempt
    /// of the job.
    pub attempts: Vec<AttemptId>,
    /// Of a batch with item specs: the result of each item, from its commit, its cache hit, or
    /// its item hit (plans/fv/jobs.md §4.3 "Item keys inside batches").
    pub items: Vec<ItemResult>,
}

impl TaskState {
    /// The output of one item of the task: `None` when it has no result for the item, or a
    /// declared item error.
    pub fn item_output(&self, item: &str) -> Option<ContentHash> {
        self.items.iter().find(|r| r.item == item).and_then(|r| r.output)
    }
}

impl TaskState {
    /// The task has its end: committed, skipped, or a terminal outcome.
    pub fn closed(&self) -> bool {
        self.commit.is_some() || self.skip.is_some() || self.terminal.is_some()
    }
}

/// One attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptState {
    pub task: TaskId,
    pub generation: u32,
    pub variant: u32,
    pub node: String,
    /// The CPU slots of the grant ([`JobRecord::Grant`]): the attempt's thread count.
    pub cpu: u32,
    /// The GPU device of the grant ([`JobRecord::Grant`]); `None` for a CPU variant.
    pub device: Option<String>,
    /// The budget generation of the task at the grant.
    pub budget: u32,
    pub lost: bool,
    pub retired: bool,
    pub end: Option<AttemptEnd>,
}

impl AttemptState {
    /// Granted, with no end and no retirement (a lost attempt is still open: it may commit).
    pub fn open(&self) -> bool {
        self.end.is_none() && !self.retired
    }
}

/// The state of one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobState {
    pub job: JobId,
    pub request_id: String,
    pub request_hash: ContentHash,
    /// The pinned revision.
    pub revision: ContentHash,
    pub policy: FailurePolicy,
    /// The stages, in request order.
    pub stages: Vec<StageState>,
    /// The tasks; shared, so that a copy of the state (the view of the records of a batch
    /// before they are durable) copies no task that it does not change.
    pub tasks: BTreeMap<TaskId, Arc<TaskState>>,
    pub attempts: BTreeMap<AttemptId, AttemptState>,
    pub pause: Option<Pause>,
    pub cancelled: bool,
    pub ended: bool,
}

impl JobState {
    /// The state after the `created` decision.
    pub fn created(record: &JobRecord) -> Result<Self, StateError> {
        let JobRecord::Created { job, request_id, request_hash, revision, stages, policy } = record else {
            return Err(StateError {
                job: record.job(),
                detail: "the first record of a job is not `created`".into(),
            });
        };
        let mut seen = BTreeSet::new();
        for s in stages {
            if !seen.insert(s.id.as_str()) {
                return Err(StateError { job: *job, detail: format!("two stages named {}", s.id) });
            }
            if let Some(a) = s.after.iter().find(|a| !seen.contains(a.as_str()) || a.as_str() == s.id) {
                return Err(StateError {
                    job: *job,
                    detail: format!("stage {} reads {a}, which is not before it", s.id),
                });
            }
        }
        Ok(Self {
            job: *job,
            request_id: request_id.clone(),
            request_hash: *request_hash,
            revision: *revision,
            policy: *policy,
            stages: stages
                .iter()
                .map(|spec| StageState {
                    spec: spec.clone(),
                    generation: 0,
                    tasks: Arc::default(),
                    open: BTreeMap::new(),
                    segments: Vec::new(),
                    granted_generation: 0,
                    granted_tasks: 0,
                    complete: false,
                    end: None,
                    key: None,
                    reuse: None,
                })
                .collect(),
            tasks: BTreeMap::new(),
            attempts: BTreeMap::new(),
            pause: None,
            cancelled: false,
            ended: false,
        })
    }

    fn err(&self, detail: String) -> StateError {
        StateError { job: self.job, detail }
    }

    /// A stage by id.
    pub fn stage(&self, id: &str) -> Option<&StageState> {
        self.stages.iter().find(|s| s.spec.id == id)
    }

    fn stage_mut(&mut self, id: &str) -> Result<&mut StageState, StateError> {
        let job = self.job;
        self.stages
            .iter_mut()
            .find(|s| s.spec.id == id)
            .ok_or_else(|| StateError { job, detail: format!("no stage {id}") })
    }

    fn attempt_mut(&mut self, id: AttemptId) -> Result<&mut AttemptState, StateError> {
        let job = self.job;
        self.attempts.get_mut(&id).ok_or_else(|| StateError { job, detail: format!("no attempt {id}") })
    }

    fn task_mut(&mut self, id: &TaskId) -> Result<&mut TaskState, StateError> {
        let job = self.job;
        self.tasks
            .get_mut(id)
            .map(Arc::make_mut)
            .ok_or_else(|| StateError { job, detail: format!("no task {id}") })
    }

    /// A task by id.
    pub fn task(&self, id: &TaskId) -> Option<&TaskState> {
        self.tasks.get(id).map(|t| &**t)
    }

    /// Every task of the job, in id order.
    pub fn task_values(&self) -> impl Iterator<Item = &TaskState> + '_ {
        self.tasks.values().map(|t| &**t)
    }

    /// Puts a task in or out of its stage's index of open tasks ([`StageState::open`]) after a
    /// change of its end or of its supersession.
    fn reindex(&mut self, id: &TaskId) {
        let Some(t) = self.tasks.get(id).cloned() else { return };
        let (open, place) = (!t.closed() && !t.superseded, t.place);
        let Some(s) = self.stages.iter_mut().find(|s| s.spec.id == t.stage) else { return };
        if open {
            s.open.insert(place, id.clone());
        } else {
            s.open.remove(&place);
        }
    }

    /// Adds a task to the state and to its stage, at the end of its plan order.
    fn insert_task(&mut self, spec: &TaskSpec, stage: &str, generation: u32) -> Result<(), StateError> {
        if self.tasks.contains_key(&spec.id) {
            return Err(self.err(format!("task {} is planned twice", spec.id)));
        }
        if spec.variants == 0 {
            return Err(self.err(format!("task {} has no variant", spec.id)));
        }
        if spec.segment.as_ref().is_some_and(|s| s.index == 0 || s.index > s.max) {
            return Err(self.err(format!("task {} is not a segment of its chain", spec.id)));
        }
        if !spec.item_specs.is_empty() && spec.item_specs.len() != spec.items.len() {
            return Err(self.err(format!(
                "task {} has item specs for {} of its {} items",
                spec.id,
                spec.item_specs.len(),
                spec.items.len()
            )));
        }
        let inputs = spec.item_input_count();
        if spec
            .item_specs
            .iter()
            .flat_map(|i| &i.inputs)
            .any(|p| usize::try_from(*p).is_ok_and(|p| p >= inputs))
        {
            return Err(self.err(format!("an item spec of task {} names an input it does not have", spec.id)));
        }
        // An item that a task reads is an item of a batch planned before it.
        if let Some(r) = spec.after_items.iter().find(|r| {
            self.tasks
                .get(&r.task)
                .is_none_or(|t| t.spec.item_specs.is_empty() || !t.spec.items.contains(&r.item))
        }) {
            return Err(self.err(format!(
                "task {} reads item {} of {}, which has no such item",
                spec.id, r.item, r.task
            )));
        }
        let s = self.stage_mut(stage)?;
        let place = s.tasks.len();
        Arc::make_mut(&mut s.tasks).push(spec.id.clone());
        s.open.insert(place, spec.id.clone());
        if spec.segment.is_some() {
            s.segments.push(spec.id.clone());
        }
        self.tasks.insert(
            spec.id.clone(),
            Arc::new(TaskState {
                spec: spec.clone(),
                stage: stage.to_string(),
                place,
                generation,
                superseded: false,
                commit: None,
                status: None,
                skip: None,
                terminal: None,
                budget: 0,
                rebound: false,
                attempts: Vec::new(),
                items: Vec::new(),
            }),
        );
        Ok(())
    }

    /// The task of the line of batch `id` that holds `item` now: the batch while it is active,
    /// else the part of its split, or the task that computes it again, that has the item.
    pub fn item_holder(&self, id: &TaskId, item: &str) -> Option<&TaskState> {
        let mut current = self.task(id)?;
        // Each step goes to a later task; the bound keeps a damaged history finite.
        for _ in 0..=self.tasks.len() {
            if !current.superseded {
                return current.spec.items.iter().any(|i| i == item).then_some(current);
            }
            current = self.replacements(&current.spec.id).find(|p| p.spec.items.iter().any(|i| i == item))?;
        }
        None
    }

    /// An item that a task reads has its end: its holder committed (with or without a result
    /// for it) or was skipped.
    fn item_satisfied(&self, r: &ItemRef) -> bool {
        self.item_holder(&r.task, &r.item).is_some_and(|t| t.commit.is_some() || t.skip.is_some())
    }

    /// The active segment `index` of a chain of a stage.
    fn active_segment(&self, stage: &str, chain: &str, index: u32) -> Option<&TaskState> {
        self.task_values().find(|t| {
            !t.superseded
                && t.stage == stage
                && t.spec.segment.as_ref().is_some_and(|s| s.chain == chain && s.index == index)
        })
    }

    /// The last active segment of the chain of a segment task.
    pub fn chain_end(&self, task: &TaskState) -> Option<&TaskState> {
        let chain = &task.spec.segment.as_ref()?.chain;
        self.task_values()
            .filter(|t| !t.superseded && t.stage == task.stage)
            .filter_map(|t| t.spec.segment.as_ref().filter(|s| s.chain == *chain).map(|s| (s.index, t)))
            .max_by_key(|(index, _)| *index)
            .map(|(_, t)| t)
    }

    /// The addition that a committed segment with `continue` requires and does not have yet:
    /// only while the segment is active (never from a superseded state), below the maximum
    /// length, and in a job that is not cancelled or ended.
    fn addition_for(&self, task: &TaskState) -> Option<JobRecord> {
        let seg = task.spec.segment.as_ref()?;
        let attempt = task.commit?.attempt;
        if self.cancelled
            || self.ended
            || task.superseded
            || task.status != Some(ChainStatus::Continue)
            || seg.index >= seg.max
            || self.stage(&task.stage).is_none_or(|s| s.end.is_some())
            || self.active_segment(&task.stage, &seg.chain, seg.index + 1).is_some()
        {
            return None;
        }
        let index = seg.index + 1;
        // The id of segment k + 1: `<chain task>/<k + 1>`, with a suffix when a superseded
        // task already has that id (a repaired chain that goes on again). A repaired segment
        // counts by the task it computes again.
        let origin = self.origin(&task.spec.id).as_str();
        let own = seg.index.to_string();
        let base = match origin.rsplit_once('/') {
            Some((head, last))
                if last == own || last.strip_prefix(&own).is_some_and(|r| r.starts_with('.')) =>
            {
                head.to_string()
            }
            _ => origin.to_string(),
        };
        let free = (1..=64)
            .map(|n| if n == 1 { format!("{base}/{index}") } else { format!("{base}/{index}.{n}") })
            .filter_map(|text| TaskId::new(&text).ok())
            .find(|id| !self.tasks.contains_key(id));
        let Some(id) = free else {
            // The chain cannot go on: a pause with the reason, never a silent stop.
            return self.pause.is_none().then(|| {
                self.pause_record(
                    PauseReason::TaskFailed,
                    &task.spec.id,
                    format!("segment {index} of chain {} has no valid task id", seg.chain),
                )
            });
        };
        let spec = TaskSpec {
            id,
            replaces: None,
            redo_of: None,
            segment: Some(Segment { chain: seg.chain.clone(), index, max: seg.max }),
            ..task.spec.clone()
        };
        Some(JobRecord::SegmentAdded {
            job: self.job,
            stage: task.stage.clone(),
            after: task.spec.id.clone(),
            attempt,
            task: Box::new(spec),
        })
    }

    /// The segment additions that committed states require and that have no record yet (a stop
    /// fell between the commit of segment k and the addition of k + 1, which are in different
    /// folders).
    fn pending_additions(&self) -> Vec<JobRecord> {
        self.task_values().filter_map(|t| self.addition_for(t)).collect()
    }

    /// The previous state of a segment k > 1: the committed output of active segment k − 1.
    fn previous_state(&self, task: &TaskSpec) -> Option<ContentHash> {
        let seg = task.segment.as_ref().filter(|s| s.index > 1)?;
        let stage = &self.task(&task.id)?.stage;
        self.active_segment(stage, &seg.chain, seg.index - 1)?.commit.map(|c| c.output)
    }

    /// The first task of the line of a task that is computed again (`redo_of`): the one the
    /// stage planned.
    pub fn origin<'a>(&'a self, id: &'a TaskId) -> &'a TaskId {
        let mut id = id;
        // Each step goes to an earlier task; the bound keeps a damaged history finite.
        for _ in 0..=self.tasks.len() {
            match self.task(id).and_then(|t| t.spec.redo_of.as_ref()) {
                Some(earlier) => id = earlier,
                None => break,
            }
        }
        id
    }

    /// The tasks that take the place of a superseded task: the parts of a split, or the task
    /// that computes it again.
    fn replacements<'a>(&'a self, id: &'a TaskId) -> impl Iterator<Item = &'a TaskState> + 'a {
        self.task_values()
            .filter(move |p| p.spec.replaces.as_ref() == Some(id) || p.spec.redo_of.as_ref() == Some(id))
    }

    /// The next attempt id.
    pub fn next_attempt(&self) -> AttemptId {
        AttemptId(self.attempts.keys().next_back().map_or(1, |a| a.0 + 1))
    }

    /// Applies one durable record. A record that cannot follow the state is a storage error
    /// of the recovery set, never repaired here.
    pub fn apply(&mut self, record: &JobRecord) -> Result<(), StateError> {
        if record.job() != self.job {
            return Err(self.err(format!("a record of job {} in this job", record.job())));
        }
        match record {
            JobRecord::Created { .. } => return Err(self.err("a second `created` decision".into())),
            JobRecord::StagePlan { stage, generation, tasks, supersedes, complete, key, rebinds, .. } => {
                let current = self
                    .stage(stage)
                    .map(|s| s.generation)
                    .ok_or_else(|| self.err(format!("no stage {stage}")))?;
                let expected = if supersedes.is_empty() { current.max(1) } else { current + 1 };
                if *generation != expected {
                    return Err(
                        self.err(format!("stage {stage}: plan generation {generation}, expected {expected}"))
                    );
                }
                if let Some(redo) = rebinds {
                    let t = self.task_mut(redo)?;
                    if t.spec.redo_of.is_none() || t.commit.is_none() || t.rebound {
                        return Err(self.err(format!("task {redo}: a rebinding with no repaired result")));
                    }
                    t.rebound = true;
                }
                for id in supersedes {
                    let t = self.task_mut(id)?;
                    if t.stage != *stage || t.superseded {
                        return Err(self.err(format!("task {id} cannot be superseded by stage {stage}")));
                    }
                    t.superseded = true;
                    self.reindex(id);
                }
                for spec in tasks {
                    self.insert_task(spec, stage, *generation)?;
                }
                let s = self.stage_mut(stage)?;
                s.generation = *generation;
                s.complete = *complete;
                if key.is_some() {
                    s.key = *key;
                }
                // A plan after a reuse record: the reuse did not pass its re-check.
                s.reuse = None;
            }
            JobRecord::Reuse { stage, key, source_job, source_stage, result, payloads, .. } => {
                let s = self.stage_mut(stage)?;
                if s.generation != 0 || s.end.is_some() || s.reuse.is_some() {
                    return Err(self.err(format!("stage {stage}: a reuse after its plan, reuse, or end")));
                }
                s.key = Some(*key);
                s.complete = true;
                s.reuse = Some(Reused {
                    job: *source_job,
                    stage: source_stage.clone(),
                    result: *result,
                    payloads: payloads.clone(),
                });
            }
            JobRecord::SegmentAdded { stage, after, attempt, task, .. } => {
                let prev = self.task(after).ok_or_else(|| self.err(format!("no segment {after}")))?;
                let (Some(seg), Some(new)) = (&prev.spec.segment, &task.segment) else {
                    return Err(self.err(format!("{after} or {} is not a segment", task.id)));
                };
                let follows = prev.stage == *stage
                    && !prev.superseded
                    && prev.status == Some(ChainStatus::Continue)
                    && prev.commit.is_some_and(|c| c.attempt == *attempt)
                    && new.chain == seg.chain
                    && new.index == seg.index + 1
                    && new.max == seg.max
                    && new.index <= new.max
                    && self.active_segment(stage, &seg.chain, new.index).is_none();
                if !follows {
                    return Err(self.err(format!("{} cannot follow segment {after}", task.id)));
                }
                let generation = self.stage(stage).map_or(1, |s| s.generation);
                self.insert_task(task, stage, generation)?;
            }
            JobRecord::Grant { attempt, task, generation, variant, node, cpu, device, .. } => {
                if self.attempts.contains_key(attempt) || *attempt != self.next_attempt() {
                    return Err(self.err(format!("attempt {attempt} is not the next attempt id")));
                }
                let t = self
                    .tasks
                    .get(task)
                    .ok_or_else(|| self.err(format!("grant of an unknown task {task}")))?;
                let (budget, of) = (t.budget, t.generation);
                if let Some(s) = self.stages.iter_mut().find(|s| s.spec.id == t.stage) {
                    s.granted_generation = s.granted_generation.max(of);
                    s.granted_tasks = s.tasks.len();
                }
                self.task_mut(task)?.attempts.push(*attempt);
                self.attempts.insert(
                    *attempt,
                    AttemptState {
                        task: task.clone(),
                        generation: *generation,
                        variant: *variant,
                        node: node.clone(),
                        cpu: *cpu,
                        device: device.clone(),
                        budget,
                        lost: false,
                        retired: false,
                        end: None,
                    },
                );
            }
            JobRecord::Hit { task, variant, output, chain, items, released, .. } => {
                if let Some(refusal) = self.lookup_refusal(record) {
                    return Err(self.err(refusal));
                }
                let t = self.task_mut(task)?;
                t.commit =
                    Some(Commit { attempt: None, variant: *variant, output: *output, released: *released });
                t.status = *chain;
                t.items = items.clone();
                self.reindex(task);
            }
            JobRecord::ItemHit { task, variant, result, released, .. } => {
                if let Some(refusal) = self.lookup_refusal(record) {
                    return Err(self.err(refusal));
                }
                let t = self.task_mut(task)?;
                match (result.output, &result.error) {
                    (Some(output), _) => {
                        t.commit =
                            Some(Commit { attempt: None, variant: *variant, output, released: *released })
                    }
                    (None, Some(code)) => t.skip = Some(code.clone()),
                    (None, None) => {}
                }
                t.items = vec![result.clone()];
                self.reindex(task);
            }
            JobRecord::Lost { attempt, .. } => self.attempt_mut(*attempt)?.lost = true,
            JobRecord::End { attempt, end, .. } => {
                let a = self.attempt_mut(*attempt)?;
                if a.end.is_some() {
                    return Err(self.err(format!("attempt {attempt} has two ends")));
                }
                a.end = Some(end.clone());
                let (task, variant) = (a.task.clone(), a.variant);
                match end {
                    AttemptEnd::Committed { output, chain, items, .. } => {
                        let t = self.task_mut(&task)?;
                        if t.closed() {
                            return Err(
                                self.err(format!("task {task}: a second commit or a commit after its end"))
                            );
                        }
                        t.commit = Some(Commit {
                            attempt: Some(*attempt),
                            variant,
                            output: *output,
                            released: false,
                        });
                        t.status = *chain;
                        t.items = items.clone();
                        self.reindex(&task);
                    }
                    AttemptEnd::Unrepresentable { reason } => {
                        self.task_mut(&task)?.terminal = Some(reason.clone());
                        self.reindex(&task);
                    }
                    _ => {}
                }
            }
            JobRecord::Retire { attempt, .. } => self.attempt_mut(*attempt)?.retired = true,
            JobRecord::Skip { task, code, .. } => {
                let t = self.task_mut(task)?;
                if t.closed() {
                    return Err(self.err(format!("task {task}: a skip after its end")));
                }
                t.skip = Some(code.clone());
                self.reindex(task);
            }
            JobRecord::Pause { reason, task, detail, .. } => {
                self.pause = Some(Pause { reason: *reason, task: task.clone(), detail: detail.clone() });
            }
            JobRecord::Resume { tasks, .. } => {
                self.pause = None;
                for id in tasks {
                    self.task_mut(id)?.budget += 1;
                }
            }
            JobRecord::Cancel { .. } => self.cancelled = true,
            JobRecord::StageEnd { stage, outcome, .. } => {
                let s = self.stage_mut(stage)?;
                if s.end.is_some() {
                    return Err(self.err(format!("stage {stage} has two ends")));
                }
                s.end = Some(outcome.clone());
            }
            JobRecord::JobEnd { .. } => self.ended = true,
        }
        Ok(())
    }

    /// Whether the attempt may still commit, and if not, why.
    pub fn may_commit(&self, attempt: AttemptId) -> Result<(), Refusal> {
        let a = self.attempts.get(&attempt).ok_or(Refusal::UnknownAttempt)?;
        if let Some(end) = &a.end {
            return Err(Refusal::AlreadyEnded(end.clone()));
        }
        if a.retired {
            return Err(Refusal::Retired);
        }
        if self.cancelled {
            return Err(Refusal::JobCancelled);
        }
        if self.ended {
            return Err(Refusal::JobEnded);
        }
        let t = self.task(&a.task).ok_or(Refusal::UnknownAttempt)?;
        if t.closed() {
            return Err(Refusal::TaskClosed);
        }
        if t.superseded {
            return Err(Refusal::Superseded);
        }
        if self.stage(&t.stage).is_some_and(|s| s.end.is_some()) {
            return Err(Refusal::StageEnded);
        }
        Ok(())
    }

    /// A result that breaks the chain contract of its task is an execution error: a segment
    /// output with no chain status, `continue` at the maximum length, or a chain status from a
    /// task that is not a segment.
    fn checked_end(&self, attempt: AttemptId, end: AttemptEnd) -> AttemptEnd {
        let spec = self.attempts.get(&attempt).and_then(|a| self.task(&a.task)).map(|t| &t.spec);
        if let AttemptEnd::Unrepresentable { reason } = &end {
            // An outcome code that the kind does not declare is an execution error.
            return if spec.is_some_and(|s| s.terminal_outcomes.iter().any(|c| c == "unrepresentable")) {
                end
            } else {
                AttemptEnd::Error {
                    code: INVALID_RESULT.into(),
                    detail: format!("the kind declares no terminal outcome `unrepresentable`: {reason}"),
                }
            };
        }
        let AttemptEnd::Committed { chain, items, .. } = &end else { return end };
        if let Some(detail) = spec.and_then(|s| Self::item_results_fault(s, items)) {
            return AttemptEnd::Error { code: INVALID_RESULT.into(), detail };
        }
        let segment = spec.and_then(|s| s.segment.as_ref());
        let detail = match (segment, chain) {
            (None, None) => return end,
            (None, Some(_)) => "a chain status from a task that is not a segment".to_string(),
            (Some(_), None) => "a segment output with no chain status".to_string(),
            (Some(s), Some(ChainStatus::Continue)) if s.index >= s.max => {
                format!("`continue` at the maximum length {} of chain {}", s.max, s.chain)
            }
            (Some(_), Some(_)) => return end,
        };
        AttemptEnd::Error { code: INVALID_RESULT.into(), detail }
    }

    /// Why the item results of a commit break the contract of a batch (plans/fv/jobs.md §4.3
    /// "Item keys inside batches"): a batch with item specs gives one result for each of its
    /// items, in order, each an output or a declared stable error; any other task gives none.
    fn item_results_fault(spec: &TaskSpec, items: &[ItemResult]) -> Option<String> {
        if spec.item_specs.is_empty() {
            return (!items.is_empty()).then(|| "item results from a task with no item specs".to_string());
        }
        if items.len() != spec.items.len() || items.iter().zip(&spec.items).any(|(r, i)| r.item != *i) {
            return Some(format!(
                "{} item results for the {} items of the batch",
                items.len(),
                spec.items.len()
            ));
        }
        items.iter().find_map(|r| match (&r.output, &r.error) {
            (Some(_), None) => None,
            (None, Some(code)) if spec.stable_item_error(code) => None,
            (None, Some(code)) => {
                Some(format!("item {}: {code} is not a stable item error of the task", r.item))
            }
            _ => Some(format!("item {}: not exactly one of an output and an error", r.item)),
        })
    }

    /// The answer to the end that a worker reports for an attempt.
    pub fn report(&self, attempt: AttemptId, end: AttemptEnd) -> Report {
        let end = self.checked_end(attempt, end);
        if let Some(stored) = self.attempts.get(&attempt).and_then(|a| a.end.clone()) {
            return if stored == end {
                Report::Stored(stored)
            } else {
                Report::Refused(Refusal::AlreadyEnded(stored))
            };
        }
        if let Err(r) = self.may_commit(attempt) {
            return Report::Refused(r);
        }
        let spec = self.attempts.get(&attempt).and_then(|a| self.task(&a.task)).map(|t| &t.spec);
        let first = JobRecord::End { job: self.job, attempt, end };
        // An end that may commit applies (`may_commit` checked what `apply` refuses). When its
        // decisions read nothing of the state after it, the end is the whole answer, with no
        // copy of the state: the coordinator reports thousands of ends to a job of thousands
        // of tasks.
        if let JobRecord::End { end, .. } = &first
            && spec.is_some_and(|s| Self::decides_nothing(s, end))
        {
            let records = vec![first];
            debug_assert_eq!(Report::Accept(records.clone()), self.decided_report(records[0].clone()));
            return Report::Accept(records);
        }
        self.decided_report(first)
    }

    /// The answer to an accepted end, decided on the state with the end applied.
    fn decided_report(&self, first: JobRecord) -> Report {
        let JobRecord::End { attempt, .. } = first else { return Report::Refused(Refusal::UnknownAttempt) };
        let mut after = self.clone();
        if after.apply(&first).is_err() {
            return Report::Refused(Refusal::UnknownAttempt);
        }
        let mut records = vec![first];
        records.extend(after.decisions_after_end(attempt));
        Report::Accept(records)
    }

    /// The end of an attempt of `spec` requires no decision, whatever the state
    /// ([`Self::decisions_after_end`]): a commit of a task that is no segment (no addition)
    /// and computes no task again (no rebinding), a release or no-fit, and a block on which
    /// the host acts (a repaired input, a freed output name).
    fn decides_nothing(spec: &TaskSpec, end: &AttemptEnd) -> bool {
        match end {
            AttemptEnd::Committed { .. } => spec.segment.is_none() && spec.redo_of.is_none(),
            AttemptEnd::Released | AttemptEnd::NoFit { .. } => true,
            AttemptEnd::Blocked {
                reason: BlockReason::InputUnavailable | BlockReason::DamagedOutput,
                ..
            } => true,
            _ => false,
        }
    }

    /// The lease of an attempt ended with no report.
    pub fn lost(&self, attempt: AttemptId) -> Vec<JobRecord> {
        let Some(a) = self.attempts.get(&attempt) else { return Vec::new() };
        if a.lost || self.may_commit(attempt).is_err() {
            return Vec::new();
        }
        let mut records = vec![JobRecord::Lost { job: self.job, attempt }];
        let lost = self.attempts_of(&a.task).filter(|(_, o)| o.budget == a.budget && o.lost).count() + 1;
        if lost >= LOST_LIMIT {
            records.extend(self.retire_open(&a.task));
            if self.pause.is_none() {
                records.push(self.pause_record(
                    PauseReason::LostAttemptBudgetExhausted,
                    &a.task,
                    format!("{lost} lost attempts"),
                ));
            }
        }
        records
    }

    /// The terminal end of the stage of an active task with a declared terminal outcome
    /// (`unrepresentable`, plans/fv/jobs.md §4.6 "A declared terminal task outcome"): the
    /// stage ends with no valid solution, no reducer waits for the payload that cannot exist,
    /// and nothing is published. `None` once the stage has its end.
    fn terminal_stage_end(&self, task: &TaskState) -> Option<JobRecord> {
        let reason = task.terminal.as_ref().filter(|_| !task.superseded)?;
        self.stage(&task.stage).filter(|s| s.end.is_none())?;
        Some(JobRecord::StageEnd {
            job: self.job,
            stage: task.stage.clone(),
            outcome: StageOutcome::NoValidSolution { reason: format!("unrepresentable: {reason}") },
        })
    }

    fn pause_record(&self, reason: PauseReason, task: &TaskId, detail: String) -> JobRecord {
        JobRecord::Pause { job: self.job, reason, task: Some(task.clone()), detail }
    }

    /// Retirements of the open attempts of a task.
    fn retire_open(&self, task: &TaskId) -> Vec<JobRecord> {
        self.attempts_of(task)
            .filter(|(_, a)| a.open())
            .map(|(id, _)| JobRecord::Retire { job: self.job, attempt: id })
            .collect()
    }

    /// The attempts of a task, in grant order (none for an unknown task).
    pub fn attempts_of<'a>(
        &'a self,
        task: &TaskId,
    ) -> impl Iterator<Item = (AttemptId, &'a AttemptState)> + 'a {
        let ids = self.task(task).map_or(&[][..], |t| t.attempts.as_slice());
        ids.iter().filter_map(|id| self.attempts.get(id).map(|a| (*id, a)))
    }

    /// The ends of a task in its current budget generation.
    fn ends_in_budget<'a>(
        &'a self,
        task: &'a TaskState,
    ) -> impl Iterator<Item = (&'a AttemptState, &'a AttemptEnd)> {
        self.attempts_of(&task.spec.id)
            .filter(move |(_, a)| a.budget == task.budget)
            .filter_map(|(_, a)| a.end.as_ref().map(|e| (a, e)))
    }

    /// The variant that the next attempt of a task uses (the first one not used up in this
    /// budget generation); `None` when every variant is used up.
    pub fn current_variant(&self, task: &TaskState) -> Option<u32> {
        (0..task.spec.variants).find(|v| {
            let ends: Vec<_> =
                self.ends_in_budget(task).filter(|(a, _)| a.variant == *v).map(|(_, e)| e).collect();
            let task_sized = ends
                .iter()
                .filter(|e| {
                    matches!(e, AttemptEnd::Resource { class: ResourceClass::TaskSized, used: None, .. })
                })
                .count();
            let memory = ends
                .iter()
                .filter(|e| {
                    matches!(e, AttemptEnd::Resource { class: ResourceClass::TaskSized, used: Some(_), .. })
                })
                .count();
            let node_side = ends
                .iter()
                .filter(|e| matches!(e, AttemptEnd::Resource { class: ResourceClass::NodeSide, .. }))
                .count();
            let task_sized_limit = if task.spec.resources_of(*v).gpu > 0 { GPU_TASK_SIZED_LIMIT } else { 1 };
            task_sized < task_sized_limit && memory < MEMORY_END_LIMIT && node_side < NODE_SIDE_LIMIT
        })
    }

    /// The reservation of the next attempt of `task` with `variant` on a node with the budget
    /// `full`: [`TaskSpec::resources_on`], except that a GPU variant that already ran out of
    /// resources in this budget generation asks for the whole GPU (all its places and its
    /// memory budget), so it runs alone on the device ([`GPU_TASK_SIZED_LIMIT`]). It waits for
    /// the other GPU tasks to end; the tasks behind it are not held up meanwhile.
    pub fn resources_of_attempt(&self, task: &TaskState, variant: u32, full: &Resources) -> Resources {
        let mut need = task.spec.resources_on(variant, full);
        // A runner ended for memory: the next attempt holds what the task was seen to use, with
        // room to grow, and at least twice its declaration; never more than the node's budget,
        // so it runs (alone, if need be) before the variant is used up.
        let used = self
            .ends_in_budget(task)
            .filter(|(a, _)| a.variant == variant)
            .filter_map(|(_, e)| match e {
                AttemptEnd::Resource { class: ResourceClass::TaskSized, used: Some(u), .. } => Some(*u),
                _ => None,
            })
            .max();
        if let Some(used) = used {
            let larger = need.memory.saturating_mul(2).max(used.saturating_add(used / 2));
            need.memory = need.memory.max(larger.min(full.memory));
        }
        if need.gpu > 0
            && self.ends_in_budget(task).any(|(a, e)| {
                a.variant == variant
                    && matches!(e, AttemptEnd::Resource { class: ResourceClass::TaskSized, .. })
            })
        {
            // One GPU whole: on a node with several, the one with the largest budget (plans/fv/
            // jobs.md §4.3 "Retry budget": the try on a slot with more of the resource that ran
            // out; [`JobState::name_devices`] puts it there).
            need.gpu = need.gpu.max(full.gpu_places_of_one());
            // On unified memory the GPU side shares the pool with the task's own memory.
            let pool = if full.unified { full.memory.saturating_sub(need.memory) } else { u64::MAX };
            need.gpu_memory = need.gpu_memory_held().max(full.gpu_memory_of_one().min(pool));
            need.gpu_lease_memory = 0;
        }
        need
    }

    /// The most memory a runner of `task` was seen to use, when one of its variants ended for
    /// memory [`MEMORY_END_LIMIT`] times in its budget generation (the second time with the
    /// larger reservation of [`Self::resources_of_attempt`]); `None` otherwise.
    pub fn ended_for_memory(&self, task: &TaskState) -> Option<u64> {
        (0..task.spec.variants).find_map(|v| {
            let used: Vec<u64> = self
                .ends_in_budget(task)
                .filter(|(a, _)| a.variant == v)
                .filter_map(|(_, e)| match e {
                    AttemptEnd::Resource { class: ResourceClass::TaskSized, used: Some(u), .. } => Some(*u),
                    _ => None,
                })
                .collect();
            (used.len() >= MEMORY_END_LIMIT).then(|| used.into_iter().max().unwrap_or(0))
        })
    }

    /// The records that supersede `task` with `parts` (pxc-8rsu: smaller tasks of its kind that
    /// together give what its readers took from it, `TaskKind::split` of the pipeline) in a new
    /// plan generation of its stage, after its open attempts are retired: the task's readers
    /// bind the parts' outputs in order ([`Self::bound_inputs`]), as after the split of a batch
    /// (plans/fv/jobs.md §4.3 "A batch is split before it is skipped"). Each part names the task
    /// it replaces. None for a task that is closed, superseded, or a segment, and for fewer
    /// than two parts.
    pub fn split(&self, task: &TaskId, parts: Vec<TaskSpec>) -> Vec<JobRecord> {
        let Some(t) = self.task(task) else { return Vec::new() };
        let Some(stage) = self.stage(&t.stage) else { return Vec::new() };
        if t.closed() || t.superseded || t.spec.segment.is_some() || parts.len() < 2 {
            return Vec::new();
        }
        let mut records = self.retire_open(task);
        records.push(JobRecord::StagePlan {
            job: self.job,
            stage: t.stage.clone(),
            generation: stage.generation + 1,
            tasks: parts.into_iter().map(|p| TaskSpec { replaces: Some(task.clone()), ..p }).collect(),
            supersedes: vec![task.clone()],
            complete: stage.complete,
            key: None,
            rebinds: None,
        });
        records
    }

    /// The decisions that the end of `attempt` requires (on the state with the end applied).
    fn decisions_after_end(&self, attempt: AttemptId) -> Vec<JobRecord> {
        let Some(a) = self.attempts.get(&attempt) else { return Vec::new() };
        let Some(task) = self.task(&a.task) else { return Vec::new() };
        let mut records = Vec::new();
        match &a.end {
            Some(AttemptEnd::Committed { .. }) => records.extend(self.decisions_after_commit(&task.spec.id)),
            Some(AttemptEnd::Released | AttemptEnd::NoFit { .. }) | None => {}
            // The host repairs the input, or freed the damaged output name: the task waits for
            // the input, or runs again.
            Some(AttemptEnd::Blocked {
                reason: BlockReason::InputUnavailable | BlockReason::DamagedOutput,
                ..
            }) => {}
            Some(AttemptEnd::Unrepresentable { .. }) => {
                records.extend(self.retire_open(&task.spec.id));
                records.extend(self.terminal_stage_end(task));
            }
            Some(AttemptEnd::Blocked { reason, detail, .. }) => {
                if self.pause.is_none() {
                    records.push(self.pause_record((*reason).into(), &task.spec.id, detail.clone()));
                }
            }
            Some(AttemptEnd::Resource { used: Some(used), .. }) => {
                // A task whose kind splits: the shortfall check gives it to the host, which
                // splits it or pauses ([`Self::shortfall`]).
                if task.spec.splits && self.ended_for_memory(task).is_some() {
                    return records;
                }
                if self.current_variant(task).is_none() && self.pause.is_none() {
                    let mib = |b: u64| b >> 20;
                    records.push(self.pause_record(
                        PauseReason::ResourceShortfall,
                        &task.spec.id,
                        format!(
                            "{} ({}) needs more memory than it can have here: its runner was ended \
                             for memory at {} MiB, also with the larger reservation, and no variant is \
                             left; a larger memory budget is needed",
                            task.spec.id,
                            task.spec.kind,
                            mib(*used)
                        ),
                    ));
                }
            }
            Some(AttemptEnd::Resource { .. }) => {
                if self.current_variant(task).is_none() && self.pause.is_none() {
                    records.push(self.pause_record(
                        PauseReason::ResourceExhausted,
                        &task.spec.id,
                        format!(
                            "all {} variants of {} ran out of resources",
                            task.spec.variants, task.spec.kind
                        ),
                    ));
                }
            }
            Some(AttemptEnd::Error { .. }) => {
                let codes: Vec<&str> = self
                    .ends_in_budget(task)
                    .filter(|(o, _)| o.variant == a.variant)
                    .filter_map(|(_, e)| match e {
                        AttemptEnd::Error { code, .. } => Some(code.as_str()),
                        _ => None,
                    })
                    .collect();
                if codes.len() >= RETRY_LIMIT {
                    records.extend(self.budget_used(task, &codes));
                }
            }
        }
        records
    }

    /// The decisions that the durable ledger requires and that have no record yet (a stop fell
    /// between an attempt end and its decision, which are in different folders). The host
    /// records them before it grants work again (plans/fv/jobs.md §4.3 "Pending task
    /// decisions"); a missing decision record never resets a budget.
    pub fn pending_decisions(&self) -> Vec<JobRecord> {
        if self.cancelled || self.ended {
            return Vec::new();
        }
        let mut state = self.clone();
        let mut records = Vec::new();
        // The consumers that a repair with another hash supersedes come first, then segment
        // additions (replay adds each one once, after the plan generations), then the stage
        // ends of declared terminal task outcomes.
        let redone: Vec<TaskId> = self
            .tasks
            .values()
            .filter(|t| t.spec.redo_of.is_some() && t.commit.is_some() && !t.superseded && !t.rebound)
            .map(|t| t.spec.id.clone())
            .collect();
        for id in redone {
            let Some(task) = state.task(&id) else { continue };
            for d in state.rebinds(task) {
                if state.apply(&d).is_ok() {
                    records.push(d);
                }
            }
        }
        let terminal: Vec<JobRecord> =
            state.task_values().filter_map(|t| state.terminal_stage_end(t)).collect();
        for d in state.pending_additions().into_iter().chain(terminal) {
            if state.apply(&d).is_ok() {
                records.push(d);
            }
        }
        let open: Vec<TaskId> =
            self.task_values().filter(|t| !t.closed() && !t.superseded).map(|t| t.spec.id.clone()).collect();
        for id in open {
            let Some(task) = state.task(&id) else { continue };
            let last = state
                .attempts_of(&id)
                .filter(|(_, a)| a.budget == task.budget)
                .filter(|(_, a)| a.end.is_some() || a.lost)
                .map(|(n, _)| n)
                .last();
            let Some(last) = last else { continue };
            let mut decisions = state.decisions_after_end(last);
            let lost = state.attempts_of(&id).filter(|(_, a)| a.budget == task.budget && a.lost).count();
            if lost >= LOST_LIMIT && state.pause.is_none() {
                decisions.extend(state.retire_open(&id));
                decisions.push(state.pause_record(
                    PauseReason::LostAttemptBudgetExhausted,
                    &id,
                    format!("{lost} lost attempts"),
                ));
            }
            for d in decisions {
                if state.apply(&d).is_ok() {
                    records.push(d);
                }
            }
        }
        records
    }

    /// The decisions that the result of a task requires (on the state with the result): the
    /// consumers that a repair with another hash supersedes, then the addition of the next
    /// segment after a `continue`.
    fn decisions_after_commit(&self, id: &TaskId) -> Vec<JobRecord> {
        let Some(task) = self.task(id) else { return Vec::new() };
        let mut records = self.rebinds(task);
        // With no rebinding the state after them is this one: no copy of it.
        if records.is_empty() {
            records.extend(self.addition_for(task));
            return records;
        }
        let mut after = self.clone();
        records.retain(|r| after.apply(r).is_ok());
        if let Some(task) = after.tasks.get(id) {
            records.extend(after.addition_for(task));
        }
        records
    }

    /// The records of a cache hit (plans/fv/jobs.md §4.3 "Lookup over variants"): the `hit`,
    /// then the decisions that its result requires. `None` when the task is not open or has an
    /// open attempt, its stage has its end, or after a cancel or the end of the job: a lookup
    /// gives no commit right. `released`: the hit binds the name of a released layer only
    /// ([`Commit::released`]).
    #[expect(clippy::too_many_arguments, reason = "the fields of the `hit` record")]
    pub fn hit(
        &self,
        task: &TaskId,
        variant: u32,
        key: ContentHash,
        source: (JobId, AttemptId),
        output: ContentHash,
        chain: Option<ChainStatus>,
        items: Vec<ItemResult>,
        released: bool,
    ) -> Option<Vec<JobRecord>> {
        let record = JobRecord::Hit {
            job: self.job,
            task: task.clone(),
            variant,
            key,
            source_job: source.0,
            source_attempt: source.1,
            output,
            chain,
            items,
            released,
        };
        self.lookup_result(task, record)
    }

    /// The records of an item hit (plans/fv/jobs.md §4.3 "Item keys inside batches"): the
    /// `item_hit` of a one-item batch, then the decisions that its result requires; `None` as
    /// for [`Self::hit`].
    pub fn item_hit(
        &self,
        task: &TaskId,
        variant: u32,
        key: ContentHash,
        source: (JobId, AttemptId),
        result: ItemResult,
        released: bool,
    ) -> Option<Vec<JobRecord>> {
        let record = JobRecord::ItemHit {
            job: self.job,
            task: task.clone(),
            variant,
            key,
            source_job: source.0,
            source_attempt: source.1,
            result,
            released,
        };
        self.lookup_result(task, record)
    }

    /// A lookup record and its decisions, when the task may take it.
    fn lookup_result(&self, task: &TaskId, record: JobRecord) -> Option<Vec<JobRecord>> {
        if self.cancelled || self.ended {
            return None;
        }
        let t = self.task(task)?;
        if self.stage(&t.stage).is_none_or(|s| s.end.is_some()) || self.lookup_refusal(&record).is_some() {
            return None;
        }
        // A task that is no segment and computes no task again needs no decision after its
        // result (no addition, no rebinding): the record is the whole answer, with no copy of
        // the state. A resumed stage replays thousands of hits into a job of thousands of
        // tasks (pxc-y4hr).
        if t.spec.segment.is_none() && t.spec.redo_of.is_none() {
            let records = vec![record];
            debug_assert_eq!(Some(records.clone()), self.decided_lookup(task, records[0].clone()));
            return Some(records);
        }
        self.decided_lookup(task, record)
    }

    /// A lookup record and the decisions on the state with it applied.
    fn decided_lookup(&self, task: &TaskId, record: JobRecord) -> Option<Vec<JobRecord>> {
        let mut after = self.clone();
        after.apply(&record).ok()?;
        let mut records = vec![record];
        records.extend(after.decisions_after_commit(task));
        Some(records)
    }

    /// Why the task of a `hit` or an `item_hit` cannot take it; `None` when it may (and for
    /// any other record). A hit needs an open task with no open attempt; an item hit also a
    /// one-item batch of its item, a well-formed result, and an error only when the kind
    /// declares it stable.
    fn lookup_refusal(&self, record: &JobRecord) -> Option<String> {
        let (task, item) = match record {
            JobRecord::Hit { task, .. } => (task, None),
            JobRecord::ItemHit { task, result, .. } => (task, Some(result)),
            _ => return None,
        };
        let open = self.task(task).is_some_and(|t| {
            !t.closed()
                && !t.superseded
                && item.is_none_or(|result| {
                    t.spec.item_specs.len() == 1
                        && t.spec.items.len() == 1
                        && t.spec.items[0] == result.item
                        && result.error.as_ref().is_none_or(|code| t.spec.stable_item_error(code))
                })
        });
        if open && item.is_none_or(ItemResult::well_formed) && !self.attempts_of(task).any(|(_, a)| a.open())
        {
            return None;
        }
        Some(match item {
            None => format!("task {task}: a cache hit of a task that is not open"),
            Some(_) => format!("task {task}: an item hit of a task that is not an open one-item batch"),
        })
    }

    /// The task can get an attempt now: active and open, with no open attempt, its
    /// dependencies satisfied, and for segment k > 1 the state of segment k − 1 committed (a
    /// repair of segment k − 1 holds it back).
    fn runnable(&self, t: &TaskState) -> bool {
        if t.closed() || t.superseded {
            return false;
        }
        let busy = self.attempts_of(&t.spec.id).any(|(_, a)| a.open() && !a.lost);
        let previous =
            t.spec.segment.as_ref().is_none_or(|s| s.index <= 1) || self.previous_state(&t.spec).is_some();
        !busy
            && previous
            && t.spec.after.iter().all(|d| self.satisfied(d))
            && t.spec.after_items.iter().all(|r| self.item_satisfied(r))
    }

    /// The tasks that may be looked up in the cache now: runnable before their first attempt,
    /// in a stage that may run, and pure computations (not ingest), in stage and plan order.
    pub fn lookup_ready(&self) -> Vec<TaskId> {
        self.lookup_ready_ids().cloned().collect()
    }

    /// Whether `task` is one of [`Self::lookup_ready`], without listing them: the check of
    /// one lookup, made once for each task of a large stage.
    pub fn lookup_ready_has(&self, task: &TaskId) -> bool {
        let ready = !(self.cancelled || self.ended || self.pause.is_some())
            && self.task(task).is_some_and(|t| {
                // Every planned or added task is in its stage's list; an active one is not
                // superseded.
                !t.superseded
                    && t.attempts.is_empty()
                    && !t.spec.reads_sources
                    && self.stage(&t.stage).is_some_and(|s| self.stage_may_run(s))
                    && self.runnable(t)
            });
        debug_assert_eq!(ready, self.lookup_ready_ids().any(|t| t == task));
        ready
    }

    /// [`Self::lookup_ready`], with no copy of the ids.
    pub fn lookup_ready_ids(&self) -> impl Iterator<Item = &TaskId> + '_ {
        let open = !(self.cancelled || self.ended || self.pause.is_some());
        self.stages
            .iter()
            .filter(move |s| open && self.stage_may_run(s))
            .flat_map(|s| self.open_tasks(s))
            .filter(|t| t.attempts.is_empty() && !t.spec.reads_sources && self.runnable(t))
            .map(|t| &t.spec.id)
    }

    /// A task that computes `task` again, whole, under a new id: `<first task>.r<n>`.
    fn redo_spec(&self, task: &TaskState) -> Option<TaskSpec> {
        let origin = self.origin(&task.spec.id).as_str();
        let id = (1..=64)
            .filter_map(|n| TaskId::new(&format!("{origin}.r{n}")).ok())
            .find(|id| !self.tasks.contains_key(id))?;
        Some(TaskSpec { id, replaces: None, redo_of: Some(task.spec.id.clone()), ..task.spec.clone() })
    }

    /// The repair of the unavailable result of a task of this job (plans/fv/jobs.md §4.5 rule
    /// 5: a committed task is never changed; the work runs as a new plan generation): the
    /// generation that supersedes the task and plans it again under a new id. Its consumers
    /// keep their bindings until the repair has its result ([`Self::rebinds`]). `None` for a
    /// task that has no result, is superseded, or whose stage has its end (a published product
    /// is restored only by bytes with its hashes), and after a cancel or the end of the job.
    pub fn repair(&self, task: &TaskId) -> Option<JobRecord> {
        if self.cancelled || self.ended {
            return None;
        }
        let t = self.task(task).filter(|t| t.commit.is_some() && !t.superseded)?;
        let stage = self.stage(&t.stage).filter(|s| s.end.is_none())?;
        let redo = self.redo_spec(t)?;
        Some(JobRecord::StagePlan {
            job: self.job,
            stage: t.stage.clone(),
            generation: stage.generation + 1,
            tasks: vec![redo],
            supersedes: vec![task.clone()],
            complete: stage.complete,
            key: None,
            rebinds: None,
        })
    }

    /// The ids of the line of a task: itself, and the tasks that it replaces in part or
    /// computes again, back to the one the stage planned.
    fn lineage(&self, id: &TaskId) -> BTreeSet<TaskId> {
        let mut out = BTreeSet::new();
        let mut next = vec![id.clone()];
        while let Some(id) = next.pop() {
            if out.insert(id.clone())
                && let Some(t) = self.task(&id)
            {
                next.extend(t.spec.replaces.iter().chain(&t.spec.redo_of).cloned());
            }
        }
        out
    }

    /// The decisions after a task that computes another one again (`redo_of`) has its result:
    /// when its output differs from the result of the task it replaces, the tasks that bound
    /// that old output get a new plan generation (plans/fv/jobs.md §4.3 "Frozen stage plan",
    /// "A chain in the frozen plan"; §4.5 rule 5). The later segments of a repaired segment
    /// are superseded with no replacement (the repaired state decides again); a consumer that
    /// has an attempt or a result is superseded and planned again under a new id, and binds
    /// the new output; a consumer with no attempt has bound nothing and binds the new output
    /// at its grant. A consumer in a stage that has its end would change a published product:
    /// the job pauses instead. Nothing when the hashes are equal: the consumers keep their keys.
    /// The generation in the stage of the repair names it (`rebinds`), also when it supersedes
    /// nothing: a task bound after it bound the new output, and replay never rebinds it.
    fn rebinds(&self, redo: &TaskState) -> Vec<JobRecord> {
        let Some(old) = redo.spec.redo_of.as_ref().and_then(|id| self.task(id)) else {
            return Vec::new();
        };
        let (Some(new), Some(before)) = (redo.commit, old.commit) else { return Vec::new() };
        if new.output == before.output || redo.rebound || redo.superseded || self.cancelled || self.ended {
            return Vec::new();
        }
        let mut later: Vec<&TaskState> = Vec::new();
        let reads_old: Box<dyn Fn(&TaskState) -> bool + '_> = match &old.spec.segment {
            Some(seg) => {
                let in_chain = |t: &TaskState| {
                    t.stage == old.stage && t.spec.segment.as_ref().is_some_and(|s| s.chain == seg.chain)
                };
                later.extend(self.task_values().filter(|t| {
                    !t.superseded
                        && in_chain(t)
                        && t.spec.segment.as_ref().is_some_and(|s| s.index > seg.index)
                }));
                // A consumer of a chain binds its end state, which changes with the repair.
                Box::new(move |c: &TaskState| c.spec.after.iter().any(|d| self.task(d).is_some_and(in_chain)))
            }
            None => {
                let line = self.lineage(&old.spec.id);
                // A reader of one item rebinds only when that item's output changed.
                let changed = |item: &str| old.item_output(item) != redo.item_output(item);
                Box::new(move |c: &TaskState| {
                    c.spec.after.iter().any(|d| line.contains(d))
                        || c.spec.after_items.iter().any(|r| line.contains(&r.task) && changed(&r.item))
                })
            }
        };
        let bound = |c: &TaskState| c.commit.is_some() || !c.attempts.is_empty();
        let consumers: Vec<&TaskState> =
            self.task_values().filter(|c| !c.superseded && reads_old(c) && bound(c)).collect();
        let mut plans: BTreeMap<&str, (Vec<TaskId>, Vec<TaskSpec>)> = BTreeMap::new();
        plans.insert(redo.stage.as_str(), Default::default());
        for t in later {
            plans.entry(t.stage.as_str()).or_default().0.push(t.spec.id.clone());
        }
        let pause = |reason, task: &TaskId, detail: String| -> Vec<JobRecord> {
            self.pause.is_none().then(|| self.pause_record(reason, task, detail)).into_iter().collect()
        };
        for c in consumers {
            if self.stage(&c.stage).is_none_or(|s| s.end.is_some()) {
                let detail = format!(
                    "the repair of {} gave another hash; the published result of stage {} cannot change",
                    old.spec.id, c.stage
                );
                return pause(PauseReason::Unavailable, &c.spec.id, detail);
            }
            // Distinct consumers have distinct first tasks, so their new ids differ.
            let Some(spec) = self.redo_spec(c) else {
                let detail = format!("{} cannot be planned again: no valid task id", c.spec.id);
                return pause(PauseReason::TaskFailed, &c.spec.id, detail);
            };
            let entry = plans.entry(c.stage.as_str()).or_default();
            entry.0.push(c.spec.id.clone());
            entry.1.push(spec);
        }
        plans
            .into_iter()
            .filter_map(|(stage, (supersedes, tasks))| {
                let s = self.stage(stage)?;
                let generation = if supersedes.is_empty() { s.generation.max(1) } else { s.generation + 1 };
                Some(JobRecord::StagePlan {
                    job: self.job,
                    stage: stage.to_string(),
                    generation,
                    tasks,
                    supersedes,
                    complete: s.complete,
                    key: None,
                    rebinds: (stage == redo.stage).then(|| redo.spec.id.clone()),
                })
            })
            .collect()
    }

    /// The end of a task whose current variant used its error budget (plans/fv/jobs.md §4.3
    /// "A batch is split before it is skipped", "Retry budget").
    fn budget_used(&self, task: &TaskState, codes: &[&str]) -> Vec<JobRecord> {
        let declared = |c: &&str| task.spec.input_errors.iter().any(|d| d == c);
        // A segment is never split or skipped: an interrupted chain is a resumable pause.
        let input_error = !task.spec.required && task.spec.segment.is_none() && codes.iter().all(declared);
        let mut records = self.retire_open(&task.spec.id);
        if !input_error {
            if self.pause.is_none() {
                records.push(self.pause_record(PauseReason::TaskFailed, &task.spec.id, codes.join(", ")));
            }
            return records;
        }
        let code = codes.last().copied().unwrap_or_default().to_string();
        if task.spec.items.len() <= 1 {
            records.push(JobRecord::Skip { job: self.job, task: task.spec.id.clone(), code });
            return records;
        }
        let mid = task.spec.items.len() / 2;
        let halves = [0..mid, mid..task.spec.items.len()];
        let mut tasks = Vec::new();
        for (n, range) in halves.into_iter().enumerate() {
            let Ok(id) = TaskId::new(&format!("{}-{}", task.spec.id, n + 1)) else {
                // The id would be too long: the split cannot go on; pause, never skip.
                return vec![self.pause_record(PauseReason::TaskFailed, &task.spec.id, code)];
            };
            // Its share of the work, at least 1 of a task that has one.
            let part = |work: u64| {
                (work * range.len() as u64 / task.spec.items.len() as u64).max(u64::from(work > 0))
            };
            tasks.push(TaskSpec {
                id,
                items: task.spec.items[range.clone()].to_vec(),
                cpu_work: part(task.spec.cpu_work),
                gpu_work: part(task.spec.gpu_work),
                // The item specs follow their items; the item keys stay the same.
                item_specs: task.spec.item_specs.get(range.clone()).map(<[_]>::to_vec).unwrap_or_default(),
                replaces: Some(task.spec.id.clone()),
                ..task.spec.clone()
            });
        }
        let stage = self.stage(&task.stage);
        records.push(JobRecord::StagePlan {
            job: self.job,
            stage: task.stage.clone(),
            generation: stage.map_or(1, |s| s.generation + 1),
            tasks,
            supersedes: vec![task.spec.id.clone()],
            complete: stage.is_some_and(|s| s.complete),
            key: None,
            rebinds: None,
        });
        records
    }

    /// Whether a task dependency is satisfied: the task committed or skipped, or it was split
    /// and every part of it is satisfied.
    fn satisfied(&self, id: &TaskId) -> bool {
        let Some(t) = self.task(id) else { return false };
        if t.spec.segment.is_some() {
            // A dependency on a chain is a dependency on its end state: the last active
            // segment, committed with `done`.
            return self
                .chain_end(t)
                .is_some_and(|e| e.commit.is_some() && e.status.is_some_and(ChainStatus::done));
        }
        if t.superseded {
            let parts: Vec<&TaskState> = self.replacements(id).collect();
            return !parts.is_empty() && parts.iter().all(|p| self.satisfied(&p.spec.id));
        }
        t.commit.is_some() || t.skip.is_some()
    }

    /// The committed outputs that a task reads: those of its `after` tasks, in order, through
    /// splits (a skipped task gives none; a chain gives its end state), then the output of each
    /// item it reads (none for an item error or a skip), then for segment k > 1 the state of
    /// segment k − 1.
    pub fn bound_inputs(&self, task: &TaskSpec) -> Vec<ContentHash> {
        let mut out = task.inputs.clone();
        for dep in &task.after {
            self.outputs_of(dep, &mut out);
        }
        for r in &task.after_items {
            out.extend(self.item_holder(&r.task, &r.item).and_then(|t| t.item_output(&r.item)));
        }
        out.extend(self.previous_state(task));
        out
    }

    /// The inputs that a task would bind if each open task it reads gave the result that
    /// `named` gives for it: [`Self::bound_inputs`], with an open task (no segment, not
    /// superseded) named by `named` (its output, and the result of each of its items). `None`
    /// when a task it reads is neither satisfied nor named, or a previous segment has no state.
    /// For the lookup of a released layer (plans/fv/jobs.md §4.5 "A released layer in a later
    /// job"), which asks whether its readers would be hits before they are ready.
    pub fn predicted_inputs(
        &self,
        task: &TaskSpec,
        named: &mut dyn FnMut(&TaskState) -> Option<Named>,
    ) -> Option<Vec<ContentHash>> {
        let open = |t: &TaskState| !(t.closed() || t.superseded || t.spec.segment.is_some());
        let mut out = task.inputs.clone();
        for dep in &task.after {
            let t = self.task(dep)?;
            if self.satisfied(dep) {
                self.outputs_of(dep, &mut out);
            } else if open(t) {
                out.extend(named(t)?.output);
            } else {
                return None;
            }
        }
        for r in &task.after_items {
            let holder = self.item_holder(&r.task, &r.item)?;
            if holder.commit.is_some() || holder.skip.is_some() {
                out.extend(holder.item_output(&r.item));
            } else if open(holder) {
                out.extend(named(holder)?.items.iter().find(|i| i.item == r.item).and_then(|i| i.output));
            } else {
                return None;
            }
        }
        if task.segment.as_ref().is_some_and(|s| s.index > 1) {
            out.push(self.previous_state(task)?);
        }
        Some(out)
    }

    /// The active tasks that read the result of `task`: those that depend on its line, and
    /// those that read one of its items. Its consumers in the plan.
    pub fn readers<'a>(&'a self, task: &'a TaskState) -> impl Iterator<Item = &'a TaskState> + 'a {
        let line = self.lineage(&task.spec.id);
        self.task_values().filter(move |c| {
            !c.superseded
                && (c.spec.after.iter().any(|d| line.contains(d))
                    || c.spec.after_items.iter().any(|r| {
                        line.contains(&r.task)
                            && self.item_holder(&r.task, &r.item).is_some_and(|h| h.spec.id == task.spec.id)
                    }))
        })
    }

    /// The tasks whose results a task binds and that hold only the name of a released layer
    /// ([`Commit::released`]): each must be made again before the task may run.
    pub fn released_producers(&self, task: &TaskSpec) -> Vec<TaskId> {
        let mut producers = Vec::new();
        for dep in &task.after {
            self.results_of(dep, &mut producers);
        }
        producers.extend(task.after_items.iter().filter_map(|r| self.item_holder(&r.task, &r.item)));
        let mut out: Vec<TaskId> = producers
            .into_iter()
            .filter(|t| t.commit.is_some_and(|c| c.released))
            .map(|t| t.spec.id.clone())
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// What clean-up keeps for this job while it has not ended (plans/fv/jobs.md §4.5 "Lifetime
    /// and clean-up"): the bound inputs of each task that may still run (also when the job is
    /// paused), the committed outputs and item outputs of each stage with no durable end except
    /// released layers, and the published results of its stages (the job result). An open
    /// attempt adds nothing: the host cannot know an output before the attempt reports it.
    /// Empty for an ended job.
    pub fn live_artifacts(&self) -> Vec<ContentHash> {
        if self.ended {
            return Vec::new();
        }
        let released: BTreeSet<ContentHash> = self.released_layers().into_iter().collect();
        let mut out = Vec::new();
        for stage in &self.stages {
            if let Some(
                StageOutcome::Ok { published: Some(p) } | StageOutcome::Partial { published: Some(p), .. },
            ) = &stage.end
            {
                out.push(*p);
            }
            if let Some(r) = &stage.reuse {
                out.push(r.result);
                out.extend(&r.payloads);
            }
        }
        for t in self.task_values().filter(|t| !t.superseded) {
            if !t.closed() {
                out.extend(self.bound_inputs(&t.spec));
            }
            if self.stage(&t.stage).is_some_and(|s| s.end.is_none()) {
                let committed = t.commit.map(|c| c.output).into_iter();
                out.extend(
                    committed
                        .chain(t.items.iter().filter_map(|i| i.output))
                        .filter(|o| !released.contains(o)),
                );
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// The committed outputs of layers (keep rule [`KeepRule::UntilConsumersEnd`]) whose
    /// consumer set has closed and ended: the planning of their stage is complete, so no task
    /// can add a reader, and each task that binds the output (through a split or a redo too)
    /// has a durable end or was superseded. Of a batch (a depth group), its item manifest and
    /// the output of each item: the maps are the bytes of the layer.
    ///
    /// The coordinator asks at every turn of its loop: the tasks that open tasks read are found
    /// once, so the answer costs the dependencies of the job, not the layers times the tasks
    /// (a depth stage has a layer for each view and as many readers).
    pub fn released_layers(&self) -> Vec<ContentHash> {
        let mut layers = self
            .task_values()
            .filter(|t| t.spec.keep == KeepRule::UntilConsumersEnd && t.commit.is_some())
            .filter(|t| self.stage(&t.stage).is_some_and(|s| s.complete))
            .peekable();
        if layers.peek().is_none() {
            return Vec::new();
        }
        // What the tasks with no end read: a layer goes only when no such task names its line.
        let mut read_by_open: BTreeSet<&TaskId> = BTreeSet::new();
        for u in self.task_values().filter(|u| !(u.closed() || u.superseded)) {
            read_by_open.extend(&u.spec.after);
            read_by_open.extend(u.spec.after_items.iter().map(|r| &r.task));
        }
        let mut out = Vec::new();
        for t in layers {
            let Some(commit) = t.commit else { continue };
            // The task and the tasks it replaces: a consumer names the first of the line.
            let mut line = vec![&t.spec.id];
            let mut at = t;
            while let Some(old) = at.spec.replaces.as_ref().or(at.spec.redo_of.as_ref()) {
                line.push(old);
                let Some(next) = self.task(old) else { break };
                at = next;
            }
            if !line.iter().any(|id| read_by_open.contains(id)) {
                out.push(commit.output);
                out.extend(t.items.iter().filter_map(|i| i.output));
            }
        }
        out
    }

    fn outputs_of(&self, id: &TaskId, out: &mut Vec<ContentHash>) {
        let mut results = Vec::new();
        self.results_of(id, &mut results);
        out.extend(results.iter().filter_map(|t| t.commit.map(|c| c.output)));
    }

    /// The committed tasks whose outputs a dependency on `id` binds, in order: the end of a
    /// chain, the parts of a split, or the task.
    fn results_of<'a>(&'a self, id: &TaskId, out: &mut Vec<&'a TaskState>) {
        let Some(t) = self.task(id) else { return };
        if t.spec.segment.is_some() {
            out.extend(
                self.chain_end(t).filter(|e| e.commit.is_some() && e.status.is_some_and(ChainStatus::done)),
            );
        } else if t.superseded {
            for part in self.replacements(id) {
                self.results_of(&part.spec.id, out);
            }
        } else if t.commit.is_some() {
            out.push(t);
        }
    }

    /// A stage may start (its tasks may be granted): every stage it reads has a usable end.
    pub fn stage_may_run(&self, stage: &StageState) -> bool {
        stage.end.is_none()
            && stage
                .spec
                .after
                .iter()
                .all(|a| self.stage(a).and_then(|s| s.end.as_ref()).is_some_and(StageOutcome::usable))
    }

    /// The active tasks of a stage (not superseded), in plan order.
    pub fn active_tasks<'a>(&'a self, stage: &'a StageState) -> impl Iterator<Item = &'a TaskState> + 'a {
        stage.tasks.iter().filter_map(|id| self.task(id)).filter(|t| !t.superseded)
    }

    /// The active tasks of a stage that have no end, in plan order: what a pass looks at, from
    /// the stage's index ([`StageState::open`]), not from every task of the stage.
    pub fn open_tasks<'a>(&'a self, stage: &'a StageState) -> impl Iterator<Item = &'a TaskState> + 'a {
        stage.open.values().filter_map(|id| self.task(id))
    }

    /// The newest plan generation of the stage has had a grant: a task of it has an attempt.
    pub fn generation_begun(&self, stage: &StageState) -> bool {
        stage.generation > 0 && stage.granted_generation == stage.generation
    }

    /// The newest plan round of the stage has had a grant: its generation has, and no task was
    /// planned after the stage's last grant.
    pub fn round_begun(&self, stage: &StageState) -> bool {
        self.generation_begun(stage) && stage.granted_tasks >= stage.tasks.len()
    }

    /// Every active task of the stage has its end and no chain waits for its next segment:
    /// a later planning round, or the product commit, may run.
    pub fn stage_settled(&self, stage: &StageState) -> bool {
        stage.open.is_empty()
            && stage.segments.iter().filter_map(|id| self.task(id)).all(|t| self.addition_for(t).is_none())
    }

    /// Every active task of a planned stage has its end: the host can run the product commit.
    pub fn stage_done(&self, stage: &StageState) -> bool {
        stage.end.is_none() && stage.complete && self.stage_settled(stage)
    }

    /// Grants for up to `max` tasks on `node`, in [`JobState::grant_order`], with no resource
    /// budget.
    pub fn grants(&self, node: &str, max: usize) -> Vec<JobRecord> {
        self.grants_within(node, max, &Resources::UNLIMITED, &Resources::UNLIMITED)
    }

    /// The variant that the next attempt of a task uses on a node with the budget `full`: the
    /// first one from the current variant on whose reservation fits the full budget.
    pub fn fitting_variant(&self, task: &TaskState, full: &Resources) -> Option<u32> {
        let current = self.current_variant(task)?;
        (current..task.spec.variants).find(|v| self.resources_of_attempt(task, *v, full).fits(full))
    }

    /// The check before the grants (plans/fv/jobs.md §4.12 "Preflight", §4.7): a task of a
    /// stage that may run whose remaining variants cannot fit the full budget of the node
    /// never waits; the job pauses with the shortfall before any grant of it. Waiting for
    /// resources that other tasks use is no shortfall.
    ///
    /// A task whose kind splits ([`TaskSpec::splits`]) is in it too where one of its variants
    /// ended for memory [`MEMORY_END_LIMIT`] times, also with the larger reservation: the host
    /// supersedes such a task with its parts ([`Self::split`]) before it writes the pause, and
    /// writes the pause only where the kind gives no parts (its smallest unit).
    pub fn shortfall(&self, full: &Resources) -> Option<JobRecord> {
        if self.cancelled || self.ended || self.pause.is_some() {
            return None;
        }
        for stage in self.stages.iter().filter(|s| self.stage_may_run(s)) {
            for t in self.open_tasks(stage) {
                if let Some(used) = self.ended_for_memory(t).filter(|_| t.spec.splits) {
                    let detail = format!(
                        "{} ({}) needs more memory than it can have here: its runner was ended for \
                         memory at {} MiB, also with the larger reservation, and it cannot be cut \
                         smaller; a larger memory budget is needed",
                        t.spec.id,
                        t.spec.kind,
                        used >> 20
                    );
                    return Some(self.pause_record(PauseReason::ResourceShortfall, &t.spec.id, detail));
                }
                if self.current_variant(t).is_none() || self.fitting_variant(t, full).is_some() {
                    continue;
                }
                let need = self.resources_of_attempt(t, self.current_variant(t).unwrap_or(0), full);
                let detail = format!(
                    "{} ({}) cannot fit the full budget of this workstation with any of its variants: {}",
                    t.spec.id,
                    t.spec.kind,
                    need.shortfall(full).unwrap_or_default()
                );
                return Some(self.pause_record(PauseReason::ResourceShortfall, &t.spec.id, detail));
            }
        }
        None
    }

    /// The memory preflight of the stages not yet planned (plans/fv/jobs.md §4.12 "Preflight"):
    /// a stage that may run later whose smallest task needs more memory than the full budget of
    /// the node (`least`, from its package before it is planned) pauses the job with the
    /// shortfall, before any grant: a job is refused before its first stage runs, not after the
    /// stages before it (pxc-76jb). A stage checks its planned tasks itself ([`Self::shortfall`]).
    pub fn memory_preflight(
        &self,
        full: &Resources,
        mut least: impl FnMut(&StageState) -> Option<u64>,
    ) -> Option<JobRecord> {
        if self.cancelled || self.ended || self.pause.is_some() {
            return None;
        }
        let stage = self
            .stages
            .iter()
            .filter(|s| s.generation == 0 && s.end.is_none())
            .find(|s| least(s).is_some_and(|m| m > full.memory))?;
        let need = least(stage).unwrap_or(0);
        let detail = format!(
            "step {} needs at least {} MiB of memory for a task and this workstation's budget is {} MiB: \
             it is refused before the steps before it run",
            stage.spec.id,
            need >> 20,
            full.memory >> 20
        );
        Some(JobRecord::Pause { job: self.job, reason: PauseReason::ResourceShortfall, task: None, detail })
    }

    /// The storage check before the first grant of a plan round (plans/fv/jobs.md §4.12
    /// "Preflight": checked again at stage planning, and after a new plan generation): a stage
    /// that may run, whose newest round has no attempt yet and whose declared layers
    /// ([`DeclaredStorage`], from `declared`; a provisional count is no proof) need more than
    /// `free` bytes, pauses the job with the shortfall. A later round of a generation is checked
    /// too (dense §5.11: the surface's blocks, whose bytes are known once its plan task has
    /// ended), with what the stage declares then. The declared bytes count only the tasks of the
    /// round that have no result yet (a cache hit writes nothing).
    pub fn storage_shortfall(
        &self,
        free: u64,
        mut declared: impl FnMut(&StageState) -> Option<DeclaredStorage>,
    ) -> Option<JobRecord> {
        if self.cancelled || self.ended || self.pause.is_some() {
            return None;
        }
        for stage in self.stages.iter().filter(|s| s.generation > 0 && self.stage_may_run(s)) {
            // A round with a grant has passed its check: the round is the generation's tasks
            // planned since the stage's last grant (all of them before its first grant).
            let from = if self.generation_begun(stage) { stage.granted_tasks } else { 0 };
            if from >= stage.tasks.len() {
                continue;
            }
            let open: Vec<&TaskState> = stage
                .open
                .range(from..)
                .filter_map(|(_, id)| self.task(id))
                .filter(|t| t.generation == stage.generation)
                .collect();
            let Some(first) = open.first() else { continue };
            let Some(d) = declared(stage).filter(|d| !d.provisional) else { continue };
            let newest = stage.tasks[from..]
                .iter()
                .filter_map(|id| self.task(id))
                .filter(|t| !t.superseded && t.generation == stage.generation)
                .count();
            let need =
                u64::try_from(u128::from(d.bytes) * open.len() as u128 / newest as u128).unwrap_or(u64::MAX);
            if need > free {
                // What fits, and what to ask for instead (each a new request, plans/plan.md §3.5).
                let offer = d.offer.as_deref().map_or_else(String::new, |o| {
                    format!("; {:.0} % of it fits: {o}", 100.0 * free as f64 / need as f64)
                });
                let detail = format!(
                    "step {} needs {need} bytes in the project store for its {} and the file system has \
                     {free} free: {} short{offer}",
                    stage.spec.id,
                    d.what,
                    need - free
                );
                return Some(self.pause_record(PauseReason::ResourceShortfall, &first.spec.id, detail));
            }
        }
        None
    }

    /// Grants for up to `max` tasks on `node`, in [`JobState::grant_order`], each with a
    /// variant that fits the full budget `full` and only while its reservation fits `free`
    /// (what the worker reports; the worker checks again when the task starts). A task that
    /// does not fit now waits; later tasks that fit are not held up by it. With no times, no
    /// room is held: [`JobState::grant_pass`] with times holds it.
    pub fn grants_within(
        &self,
        node: &str,
        max: usize,
        free: &Resources,
        full: &Resources,
    ) -> Vec<JobRecord> {
        self.grant_pass(node, max, free, full, None).grants
    }

    /// The grants of one pass ([`JobState::grants_within`]), and the room held for the first
    /// task that waits (pxc-81h9; plans/fv/jobs.md §4.7 "Small tasks can fill gaps").
    ///
    /// The hold: the first task in grant order that does not fit `free` for want of memory, GPU
    /// places, GPU memory or scratch space (not CPU slots alone: a stage that holds few slots
    /// comes first in [`JobState::grant_order`] already), of a stage with nothing in flight
    /// (tasks queued behind their own stage's attempts are its progress, not a wait, as in
    /// [`JobState::waiting_for`]), keeps the room of its reservation, when
    /// `times` say by when the attempts in flight on `node` and the grants of the pass free it
    /// ([`JobState::room_frees_in`]). A later task then gets a grant when its measured time says
    /// it ends before the room frees (it fills a gap), or when it fits what the room leaves
    /// spare at that time (its grant then takes that spare), as in backfilling: the waiting task
    /// starts when its room is free, not after a stream of smaller tasks that each take the
    /// place an end freed (gopro-415 fuse-0005 waited 200 s behind C10 colour tasks). With no
    /// measured times nothing is held, as before: a hold whose end is not known could keep the
    /// node idle for as long as an attempt runs. A later task of the waiting task's own stage
    /// that fits runs, and the hold ends: the stage makes progress.
    ///
    /// The CPU slots (plans/fv/platform.md §3.10 rule 4; plans/fv/jobs.md §4.7: only a profile
    /// that fixes its thread count waits for it, and no kind does): each task needs the least of
    /// its declaration ([`least_cpu`]) free, in grant order; the slots that the pass leaves then
    /// go to its grants in the same order, each up to its declaration. So a task that declares
    /// the whole node starts beside the work of another stage that holds a part of it, and that
    /// work, ready in the same pass, starts beside it (pxc-0qk1). A grant keeps its slots for
    /// its whole attempt, so beyond its least it takes only what leaves each other stage that
    /// wants slots its share ([`CpuShares::room`]): work of another stage that is ready a
    /// moment later starts on that share, not after the grant's attempt (pxc-mve9: a C6 fuse
    /// tile alone in its pass took all 32 slots for 91-201 s while it kept 7-17 cores busy).
    /// Only the slots spare beside a held room are spread.
    pub fn grant_pass(
        &self,
        node: &str,
        max: usize,
        free: &Resources,
        full: &Resources,
        times: Option<&PassTimes<'_>>,
    ) -> GrantPass {
        if self.cancelled || self.ended || self.pause.is_some() {
            return GrantPass::default();
        }
        let mut next = self.next_attempt().0;
        let mut out = Vec::new();
        let mut most = Vec::new();
        // The grants of the pass as the hold counts them: what each holds and its measured time.
        let mut given: Vec<(Resources, Option<f64>)> = Vec::new();
        // The held room, when it frees (ms from now), and what it leaves spare then.
        let mut held: Option<(Resources, f64, Resources)> = None;
        let mut held_stage: Option<&str> = None;
        let flying = self.held_cpu();
        let mut free = *free;
        'stages: for stage in self.grant_order() {
            for t in self.open_tasks(stage) {
                if out.len() >= max {
                    break 'stages;
                }
                if !self.runnable(t) {
                    continue;
                }
                let Some(variant) = self.fitting_variant(t, full) else { continue };
                let need = self.resources_of_attempt(t, variant, full);
                let least = Resources { cpu: least_cpu(&need, full.cpu), ..need };
                if !least.fits(&free) {
                    if held.is_none()
                        && held_stage.is_none()
                        && let Some(times) = times
                        && !(Resources { cpu: 0, ..least }).fits(&free)
                        && !self.in_flight(stage, &flying, &out)
                    {
                        held = self
                            .room_frees_in(node, &least, &free, &given, full, times)
                            .map(|(by, spare)| (least, by, spare));
                        held_stage = held.is_some().then_some(stage.spec.id.as_str());
                    }
                    continue;
                }
                let ms = times.and_then(|times| (times.ms)(&t.spec, variant));
                if held_stage == Some(stage.spec.id.as_str()) {
                    held = None;
                } else if let Some((_, by, spare)) = &mut held
                    && !ms.is_some_and(|ms| ms <= *by)
                {
                    if !least.fits(spare) {
                        continue;
                    }
                    *spare = less(spare, &least);
                }
                free = free.minus(&least);
                most.push(need.cpu);
                given.push((least, ms));
                out.push(JobRecord::Grant {
                    job: self.job,
                    attempt: AttemptId(next),
                    task: t.spec.id.clone(),
                    generation: t.generation,
                    variant,
                    node: node.to_string(),
                    cpu: least.cpu,
                    device: None,
                });
                next += 1;
            }
        }
        let mut shares = self.cpu_shares(full);
        for g in &out {
            if let (Some(stage), JobRecord::Grant { cpu, .. }) = (self.stage_of_grant(g), g) {
                shares.hold(stage, *cpu);
            }
        }
        if let Some((_, _, spare)) = &held {
            free.cpu = free.cpu.min(spare.cpu);
        }
        self.spread_cpu(&mut out, &most, &mut free, &mut shares);
        GrantPass { grants: out, held: held.map(|(room, ..)| room) }
    }

    /// In how many ms the room `least` is free on `node`, from `free`, and what is spare beside
    /// it then: the attempts in flight on the node and the grants of the pass (`given`, each
    /// with its measured time) free theirs in the order of their measured ends, and the room is
    /// free at the end that makes it fit. An attempt's end is its measured time less the time it
    /// has run; one that has run longer than measured counts half its measured time left.
    /// `None` when an attempt with no measured time comes before the room fits, or when it never
    /// fits (others hold the rest): then nothing is held.
    fn room_frees_in(
        &self,
        node: &str,
        least: &Resources,
        free: &Resources,
        given: &[(Resources, Option<f64>)],
        full: &Resources,
        times: &PassTimes<'_>,
    ) -> Option<(f64, Resources)> {
        let mut ends: Vec<(Option<f64>, Resources)> = given.iter().map(|(r, ms)| (*ms, *r)).collect();
        for (id, a) in self.attempts.iter().filter(|(_, a)| a.open() && !a.lost && a.node == node) {
            let Some(t) = self.task(&a.task) else { continue };
            let holds = Resources { cpu: a.cpu, ..self.resources_of_attempt(t, a.variant, full) };
            let left = (times.ms)(&t.spec, a.variant).map(|ms| match (times.ran)(*id) {
                Some(ran) if ran < ms => ms - ran,
                _ => ms / 2.0,
            });
            ends.push((left, holds));
        }
        // Known ends first, the soonest first; unknown ones last.
        ends.sort_by(|a, b| match (a.0, b.0) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        });
        let mut room = *free;
        for (left, holds) in ends {
            let left = left?;
            room.cpu = room.cpu.saturating_add(holds.cpu);
            room.memory = room.memory.saturating_add(holds.memory);
            room.scratch = room.scratch.saturating_add(holds.scratch);
            room.gpu = room.gpu.saturating_add(holds.gpu);
            room.gpu_memory = room.gpu_memory.saturating_add(holds.gpu_memory);
            if least.fits(&room) {
                return Some((left, less(&room, least)));
            }
        }
        None
    }

    /// A stage with an attempt in flight: one that holds CPU slots (`flying`,
    /// [`JobState::held_cpu`]) or has a grant among `grants`.
    fn in_flight(&self, stage: &StageState, flying: &BTreeMap<&str, u32>, grants: &[JobRecord]) -> bool {
        flying.contains_key(stage.spec.id.as_str())
            || grants.iter().any(|g| self.stage_of_grant(g) == Some(stage.spec.id.as_str()))
    }

    /// The stage of the task of a grant record.
    fn stage_of_grant(&self, grant: &JobRecord) -> Option<&str> {
        let JobRecord::Grant { task, .. } = grant else { return None };
        self.task(task).map(|t| t.stage.as_str())
    }

    /// The CPU slots that the attempts in flight of each stage hold (a lost attempt: none, as
    /// it does not keep its task from a new attempt).
    fn held_cpu(&self) -> BTreeMap<&str, u32> {
        let mut held: BTreeMap<&str, u32> = BTreeMap::new();
        for a in self.attempts.values().filter(|a| a.open() && !a.lost) {
            if let Some(t) = self.task(&a.task) {
                let h = held.entry(t.stage.as_str()).or_default();
                *h = h.saturating_add(a.cpu);
            }
        }
        held
    }

    /// A stage that wants CPU slots: it may run, and it has an open task or a plan round to
    /// come.
    fn wants_cpu(&self, stage: &StageState) -> bool {
        self.stage_may_run(stage) && stage.reuse.is_none() && (!stage.complete || !stage.open.is_empty())
    }

    /// The shares of the CPU slots before the grants of a pass on a node with the budget `full`.
    fn cpu_shares(&self, full: &Resources) -> CpuShares<'_> {
        CpuShares {
            share: least_share(full.cpu),
            wanting: self.stages.iter().filter(|s| self.wants_cpu(s)).map(|s| s.spec.id.as_str()).collect(),
            held: self.held_cpu(),
        }
    }

    /// Gives the CPU slots of `free` to `grants` in their order, each up to `most` (its
    /// declaration on the node) and only those that leave the other stages their share
    /// ([`CpuShares::room`]), and takes them from `free`: the second step of the CPU slots of a
    /// pass ([`JobState::grants_within`]). `shares` holds the grants' least already.
    fn spread_cpu<'a>(
        &'a self,
        grants: &mut [JobRecord],
        most: &[u32],
        free: &mut Resources,
        shares: &mut CpuShares<'a>,
    ) {
        for (grant, most) in grants.iter_mut().zip(most) {
            let Some(stage) = self.stage_of_grant(grant) else { continue };
            if let JobRecord::Grant { cpu, .. } = grant {
                let more = most.saturating_sub(*cpu).min(free.cpu.saturating_sub(shares.room(stage)));
                *cpu += more;
                free.cpu -= more;
                shares.hold(stage, more);
            }
        }
    }

    /// The reservation of `grant` (a grant record of this state's tasks, applied or not): its
    /// variant's ([`JobState::resources_of_attempt`]) with the CPU slots it got.
    pub fn granted(&self, grant: &JobRecord, full: &Resources) -> Option<Resources> {
        let JobRecord::Grant { task, variant, cpu, .. } = grant else { return None };
        let t = self.task(task)?;
        Some(Resources { cpu: *cpu, ..self.resources_of_attempt(t, *variant, full) })
    }

    /// The ready tasks that `grants` (this pass's grants within `free`) leave waiting, counted by
    /// what each lacks first of what the grants leave free: `gpu` (a GPU place), `gpu_memory`,
    /// `memory`, `scratch`, `cpu` (CPU slots), or `slot` (it fits, but the pass's slots ran
    /// out). Unlike [`JobState::waiting_for`] every ready task counts, those queued behind their
    /// own stage's attempts too: a report for the run's trace (pxc-srrt) that no decision reads.
    pub fn ready_left(
        &self,
        grants: &[JobRecord],
        free: &Resources,
        full: &Resources,
    ) -> BTreeMap<&'static str, u64> {
        let mut out = BTreeMap::new();
        if self.cancelled || self.ended || self.pause.is_some() {
            return out;
        }
        let mut granted = BTreeSet::new();
        let mut left = *free;
        for g in grants {
            if let JobRecord::Grant { task, .. } = g
                && let Some(need) = self.granted(g, full)
            {
                granted.insert(task);
                left = left.minus(&need);
            }
        }
        for stage in self.grant_order() {
            for t in self.open_tasks(stage).filter(|t| !granted.contains(&t.spec.id) && self.runnable(t)) {
                let Some(variant) = self.fitting_variant(t, full) else { continue };
                let need = self.resources_of_attempt(t, variant, full);
                let need = Resources { cpu: least_cpu(&need, full.cpu), ..need };
                let what = if need.gpu > left.gpu {
                    "gpu"
                } else if need.gpu_memory_from(&left) > left.gpu_memory {
                    "gpu_memory"
                } else if need.memory_from(&left) > left.memory {
                    "memory"
                } else if need.scratch > left.scratch {
                    "scratch"
                } else if need.cpu > left.cpu {
                    "cpu"
                } else {
                    "slot"
                };
                *out.entry(what).or_default() += 1;
            }
        }
        out
    }

    /// The first ready task whose kind splits that waits for more than `free` holds though it fits
    /// the node's budget `full`, with what its next attempt asks for: the variant that a grant
    /// pass would give it ([`JobState::fitting_variant`]), also where a later variant would fit
    /// `free` (on unified memory a GPU variant waits for its GPU memory too).
    pub fn splittable_wait(&self, free: &Resources, full: &Resources) -> Option<(&TaskState, Resources)> {
        if self.cancelled || self.ended || self.pause.is_some() {
            return None;
        }
        self.grant_order()
            .into_iter()
            .flat_map(|stage| self.open_tasks(stage))
            .filter(|t| t.spec.splits && self.runnable(t))
            .filter_map(|t| Some((t, self.resources_of_attempt(t, self.fitting_variant(t, full)?, full))))
            .find(|(_, need)| !(Resources { cpu: least_cpu(need, full.cpu), ..*need }).fits(free))
    }

    /// What the first ready task that `grants` (this pass's grants within `free` and `slots`)
    /// left out waits for, in words: a GPU slot, GPU memory, memory, scratch space, CPU cores,
    /// or a free slot (plans/fv/jobs.md §4.7 "Waiting is shown"). Only a task of a stage with
    /// nothing in flight counts: tasks queued behind their own stage's attempts are its
    /// progress, not a wait. `None` when no ready task waits. A task that cannot fit the full
    /// budget is a shortfall ([`JobState::shortfall`]), not a wait.
    pub fn waiting_for(
        &self,
        grants: &[JobRecord],
        slots: usize,
        free: &Resources,
        full: &Resources,
    ) -> Option<String> {
        if self.cancelled || self.ended || self.pause.is_some() {
            return None;
        }
        let mut granted = BTreeSet::new();
        let mut left = *free;
        for g in grants {
            if let JobRecord::Grant { task, .. } = g
                && let Some(need) = self.granted(g, full)
            {
                granted.insert(task);
                left = left.minus(&need);
            }
        }
        // The stages with an active task that has an attempt in flight or a grant among `grants`.
        let flying: BTreeSet<&str> = self
            .attempts
            .values()
            .filter(|a| a.open() && !a.lost)
            .map(|a| &a.task)
            .chain(granted.iter().copied())
            .filter_map(|id| self.task(id))
            .filter(|t| !t.superseded)
            .map(|t| t.stage.as_str())
            .collect();
        let t = self
            .grant_order()
            .into_iter()
            .filter(|stage| !flying.contains(stage.spec.id.as_str()))
            .flat_map(|stage| self.open_tasks(stage))
            .find(|t| self.runnable(t) && self.fitting_variant(t, full).is_some())?;
        let need = self.resources_of_attempt(t, self.fitting_variant(t, full)?, full);
        let need = Resources { cpu: least_cpu(&need, full.cpu), ..need };
        let what = if need.gpu > left.gpu {
            "a GPU slot"
        } else if need.gpu_memory_from(&left) > left.gpu_memory {
            "GPU memory"
        } else if need.memory_from(&left) > left.memory {
            "memory"
        } else if need.scratch > left.scratch {
            "scratch space"
        } else if need.cpu > left.cpu {
            "CPU cores"
        } else if grants.len() >= slots {
            "a free slot"
        } else {
            return None;
        };
        Some(format!("waiting for {what} (task {})", t.spec.id))
    }

    /// The speed rule (plans/fv/jobs.md §4.7, "If no GPU worker is free"), applied to the grants
    /// of a pass: a ready task runs its CPU variant when the measured times (`times`) say that it
    /// ends there before the GPU would end it. The GPU end is the wait for the device, plus the
    /// task's own GPU time.
    ///
    /// The wait is the device time of the GPU attempts ahead of the task: those in flight (half
    /// done, on the average), the GPU grants of the pass before it, and the waiting tasks before
    /// it. A GPU task holds the device alone for its device part (worker/src/device.rs), so the
    /// measured hold of its class counts whole ([`PassTimes::device`]): three C6 prepare tasks of
    /// 11 s holds kept the device busy while the C8 solve blocks granted beside them waited 105 s
    /// at the lock on their CPU slots (pxc-b7ak, pxc-4d3d). Where no hold is measured, an attempt
    /// counts its own time by its share of the GPU places (`gpu` of its variant over the node's)
    /// in the wait of a task that waits for a place, as the GPU tasks of the node run side by
    /// side (pxc-aol6), and nothing in the wait of a task granted a place. The own GPU time is
    /// the measured time less the measured wait for the device that it held.
    ///
    /// So a GPU grant of `grants` that fits the GPU places but would wait longer for the device
    /// than its CPU variant takes becomes a grant of that variant, when the CPU variant fits what
    /// the pass leaves (its slots given back); and a ready task whose GPU variant does not fit
    /// the GPU free now gets a CPU grant after `grants`, up to `slots` in all. A CPU variant never
    /// takes CPU slots that ready CPU tasks need: none runs while a ready CPU task has no grant.
    /// A variant not measured yet takes the time of a measured one of the other kind (CPU or GPU)
    /// by the ratio its kind declares ([`TaskSpec::cpu_per_gpu_milli`], [`own_ms`]): so a kind
    /// whose CPU variant never ran on a GPU node can still take it while the GPU is busy
    /// (pxc-nwvs). With no measurement on either side, or none on one and no ratio, there is no
    /// comparison: the task keeps its GPU variant. So does a task that declares more than
    /// [`CPU_STANDS_IN_MILLI`], whatever is measured: the wait of the last of a long queue is
    /// longer than any CPU variant, but the slots and the memory that a slow one holds are those
    /// of the GPU tasks before it (pxc-j4u1).
    pub fn cpu_instead(
        &self,
        node: &str,
        grants: &mut Vec<JobRecord>,
        slots: usize,
        free: &Resources,
        full: &Resources,
        times: &PassTimes<'_>,
    ) {
        if self.cancelled || self.ended || self.pause.is_some() {
            return;
        }
        let gpu = |spec: &TaskSpec, v: u32| spec.profile_of(v) != CPU_PROFILE;
        let mut granted = BTreeSet::new();
        let mut left = *free;
        let mut next = self.next_attempt().0;
        let mut shares = self.cpu_shares(full);
        for g in grants.iter() {
            if let JobRecord::Grant { task, attempt, .. } = g
                && let Some(need) = self.granted(g, full)
            {
                granted.insert(task.clone());
                left = left.minus(&need);
                next = next.max(attempt.0 + 1);
                if let Some(stage) = self.stage_of_grant(g) {
                    shares.hold(stage, need.cpu);
                }
            }
        }
        // The time a GPU attempt of a task on a variant keeps the device from the tasks after it.
        let places = full.gpu.max(1) as f64;
        let on_device = |t: &TaskState, v: u32| match (times.device)(&t.spec, v) {
            Some(d) => Some(d.held_ms),
            None => {
                let share = (self.resources_of_attempt(t, v, full).gpu.max(1) as f64 / places).min(1.0);
                own_ms(&t.spec, v, times).map(|m| m * share)
            }
        };
        // Each variant with the least of its CPU slots ([`least_cpu`]), and its declaration.
        let least = |t: &TaskState, v: u32| {
            let need = self.resources_of_attempt(t, v, full);
            (Resources { cpu: least_cpu(&need, full.cpu), ..need }, need.cpu)
        };
        // The CPU variant of `t` that fits `room` and ends before the GPU would end it after a
        // wait of `ahead`.
        let cheaper = |t: &TaskState, v: u32, ahead: f64, room: &Resources| {
            if t.spec.cpu_per_gpu_milli > CPU_STANDS_IN_MILLI {
                return None;
            }
            let gpu_ms = own_ms(&t.spec, v, times)?;
            let c = (v + 1..t.spec.variants).find(|c| !gpu(&t.spec, *c) && least(t, *c).0.fits(room))?;
            own_ms(&t.spec, c, times).is_some_and(|cpu_ms| cpu_ms < ahead + gpu_ms).then_some(c)
        };
        // A ready CPU task that got no slot: the CPU is not free for a CPU variant.
        let cpu_wanted = self.grant_order().into_iter().flat_map(|stage| self.open_tasks(stage)).any(|t| {
            !granted.contains(&t.spec.id)
                && self.runnable(t)
                && self.fitting_variant(t, full).is_some_and(|v| !gpu(&t.spec, v))
        });
        // The GPU work before a waiting task: the GPU attempts in flight (half done, on the
        // average), then the GPU grants of the pass in their order. A task granted a GPU place
        // waits only for the measured holds (`held`): by the share of the places, the tasks that
        // hold a place run side by side.
        let (mut ahead, mut held): (f64, f64) = (0.0, 0.0);
        for a in self.attempts.values().filter(|a| a.open() && !a.lost) {
            if let Some(t) = self.task(&a.task).filter(|t| gpu(&t.spec, a.variant)) {
                ahead += on_device(t, a.variant).unwrap_or(0.0) / 2.0;
                held += (times.device)(&t.spec, a.variant).map_or(0.0, |d| d.held_ms / 2.0);
            }
        }
        for g in grants.iter_mut() {
            let had = self.granted(g, full);
            let JobRecord::Grant { task, variant, cpu, device, .. } = g else { continue };
            let Some(t) = self.task(task).filter(|t| gpu(&t.spec, *variant)) else { continue };
            let Some(had) = had else { continue };
            let room = left.plus(&had);
            match cheaper(t, *variant, held, &room).filter(|_| !cpu_wanted) {
                Some(c) => {
                    let (need, most) = least(t, c);
                    let spare = room.cpu.saturating_sub(shares.room(&t.stage));
                    let need = Resources { cpu: most.min(spare).max(need.cpu), ..need };
                    left = room.minus(&need);
                    shares.release(&t.stage, had.cpu);
                    shares.hold(&t.stage, need.cpu);
                    *variant = c;
                    *cpu = need.cpu;
                    *device = None;
                }
                None => {
                    ahead += on_device(t, *variant).unwrap_or(0.0);
                    held += (times.device)(&t.spec, *variant).map_or(0.0, |d| d.held_ms);
                }
            }
        }
        if cpu_wanted {
            return;
        }
        let mut out = Vec::new();
        for stage in self.grant_order() {
            for t in self.open_tasks(stage) {
                if grants.len() + out.len() >= slots {
                    grants.extend(out);
                    return;
                }
                if granted.contains(&t.spec.id) || !self.runnable(t) {
                    continue;
                }
                let Some(v) = self.fitting_variant(t, full) else { continue };
                if !gpu(&t.spec, v) || least(t, v).0.fits(&left) {
                    continue;
                }
                let Some(c) = cheaper(t, v, ahead, &left) else {
                    ahead += on_device(t, v).unwrap_or(0.0);
                    continue;
                };
                // The slots left up to its declaration, those that leave the other stages their
                // share: it comes after the pass's grants.
                let (need, most) = least(t, c);
                let spare = left.cpu.saturating_sub(shares.room(&t.stage));
                let need = Resources { cpu: most.min(spare).max(need.cpu), ..need };
                left = left.minus(&need);
                shares.hold(&t.stage, need.cpu);
                out.push(JobRecord::Grant {
                    job: self.job,
                    attempt: AttemptId(next),
                    task: t.spec.id.clone(),
                    generation: t.generation,
                    variant: c,
                    node: node.to_string(),
                    cpu: need.cpu,
                    device: None,
                });
                next += 1;
            }
        }
        grants.extend(out);
    }

    /// Names the device of each GPU grant among `grants` on a node with several GPU slots
    /// (plans/fv/jobs.md §4.7 "GPU slots"; the pass itself fits the grants to the sum of the
    /// slots): `devices` is what is free of each slot now, by its device line
    /// ([`crate::Executor::free_devices`]). Each GPU grant goes to the slot where it fits with the
    /// most GPU places free, then the most GPU memory, so the GPU tasks spread over the GPUs; the
    /// whole-GPU try after a task ran out of GPU memory ([`Self::resources_of_attempt`]) fits only
    /// the largest GPU. A GPU grant that fits no slot is taken out of the pass: its task waits, as
    /// one that does not fit the node. The attempts of the grants that stay are numbered again in
    /// their order, so they follow on with no gap. With no `devices` (one GPU), nothing changes.
    pub fn name_devices(
        &self,
        grants: &mut Vec<JobRecord>,
        devices: &[(String, Resources)],
        full: &Resources,
    ) {
        if devices.is_empty() {
            return;
        }
        let mut left: Vec<(String, Resources)> = devices.to_vec();
        let first = grants.iter().find_map(|g| match g {
            JobRecord::Grant { attempt, .. } => Some(attempt.0),
            _ => None,
        });
        grants.retain_mut(|g| {
            let need = self.granted(g, full);
            let JobRecord::Grant { task, variant, device, .. } = g else { return true };
            let on_gpu = self.task(task).is_some_and(|t| t.spec.profile_of(*variant) != CPU_PROFILE);
            let Some(need) = need.filter(|_| on_gpu) else { return true };
            let gpu = Resources {
                gpu: need.gpu,
                gpu_memory: need.gpu_memory,
                gpu_lease_memory: need.gpu_lease_memory,
                ..Resources::default()
            };
            // The first of equal slots: `max_by_key` gives the last.
            let best = left.iter_mut().rev().filter(|(_, free)| gpu.fits(free)).max_by_key(|(_, free)| {
                (free.gpu, free.gpu_memory.saturating_sub(gpu.gpu_memory_from(free)))
            });
            match best {
                Some((name, free)) => {
                    *free = free.minus(&gpu);
                    *device = Some(name.clone());
                    true
                }
                None => false,
            }
        });
        if let Some(first) = first {
            for (k, g) in grants.iter_mut().enumerate() {
                if let JobRecord::Grant { attempt, .. } = g {
                    *attempt = AttemptId(first + k as u64);
                }
            }
        }
    }

    /// Writes `device` into the grants of GPU variants among `grants`.
    pub fn name_device(&self, grants: &mut [JobRecord], device: Option<&str>) {
        for grant in grants {
            if let JobRecord::Grant { task, variant, device: named, .. } = grant
                && self.task(task).is_some_and(|t| t.spec.profile_of(*variant) != CPU_PROFILE)
            {
                *named = device.map(str::to_string);
            }
        }
    }

    /// The stages that may run, in the order their ready tasks get slots (plans/fv/jobs.md §4.7
    /// "the next task of a dependency chain ..., then earliest stage"): the stage whose attempts
    /// in flight hold the fewest CPU slots first, then the one with the fewest ready tasks
    /// ([`JobState::runnable`]), then plan order; inside a stage, plan order. A stage that runs
    /// beside a stage holding most of the node thus gets the slots that free up first, also
    /// when the other has more tasks ready (pxc-mve9: C8 to C10 run beside C6 on gopro-415, not
    /// after it); two stages that hold as many (an export beside the depth maps) end their short
    /// chains in seconds, not after every task of the long stage has had a slot, and the long
    /// stage loses a slot only for those few tasks. Ready tasks, not open ones: the tasks that
    /// wait for a task of their own stage do not make its chain look long (pxc-zbe8: on a 40 GiB
    /// node C8's last solve, with its 18 meshes open behind it, came after each of C6's 8 fuse
    /// tiles, which took the memory one after the other, so C8 to C10 ran after C6). No result
    /// depends on the order.
    fn grant_order(&self) -> Vec<&StageState> {
        let held = self.held_cpu();
        let mut stages: Vec<((u32, usize), &StageState)> = self
            .stages
            .iter()
            .filter(|s| self.stage_may_run(s))
            .map(|s| {
                let holds = held.get(s.spec.id.as_str()).copied().unwrap_or(0);
                ((holds, self.open_tasks(s).filter(|t| self.runnable(t)).count()), s)
            })
            .collect();
        // A stable sort: plan order among stages that hold and have as many.
        stages.sort_by_key(|(order, _)| *order);
        stages.into_iter().map(|(_, s)| s).collect()
    }

    /// Stage ends that follow from other ends: "not run" for a stage that reads a stage with
    /// no usable result, or that the "stop" policy keeps from starting (plans/plan.md §4.3).
    pub fn passed_on_ends(&self) -> Vec<JobRecord> {
        let mut ends: BTreeMap<&str, StageOutcome> = BTreeMap::new();
        let end_of = |id: &str, ends: &BTreeMap<&str, StageOutcome>| -> Option<StageOutcome> {
            ends.get(id).cloned().or_else(|| self.stage(id).and_then(|s| s.end.clone()))
        };
        let terminal = self.stages.iter().any(|s| s.end.as_ref().is_some_and(|e| !e.usable()));
        for s in &self.stages {
            if s.end.is_some() {
                continue;
            }
            let upstream = s.spec.after.iter().find(|a| end_of(a, &ends).is_some_and(|e| !e.usable()));
            if let Some(up) = upstream {
                ends.insert(&s.spec.id, StageOutcome::DependencyUnusable { upstream: up.clone() });
            } else if terminal && self.policy == FailurePolicy::Stop && !self.started(s) {
                ends.insert(&s.spec.id, StageOutcome::StoppedByPolicy);
            }
        }
        self.stages
            .iter()
            .filter_map(|s| ends.remove(s.spec.id.as_str()).map(|outcome| (s, outcome)))
            .map(|(s, outcome)| JobRecord::StageEnd { job: self.job, stage: s.spec.id.clone(), outcome })
            .collect()
    }

    /// A stage has started when it reuses a result or one of its tasks has a grant.
    fn started(&self, stage: &StageState) -> bool {
        stage.reuse.is_some()
            || stage.tasks.iter().any(|id| self.task(id).is_some_and(|t| !t.attempts.is_empty()))
    }

    /// Cancels the job: the cancel and the retirement of every open attempt.
    pub fn cancel(&self) -> Vec<JobRecord> {
        if self.cancelled || self.ended {
            return Vec::new();
        }
        let mut records = vec![JobRecord::Cancel { job: self.job }];
        records.extend(
            self.attempts
                .iter()
                .filter(|(_, a)| a.open())
                .map(|(id, _)| JobRecord::Retire { job: self.job, attempt: *id }),
        );
        records
    }

    /// Resumes a paused job. A task that paused it gets a new budget generation, after its
    /// open attempts are retired.
    pub fn resume(&self) -> Vec<JobRecord> {
        let Some(pause) = &self.pause else { return Vec::new() };
        if self.cancelled || self.ended {
            return Vec::new();
        }
        let mut records = Vec::new();
        let mut tasks = Vec::new();
        if let Some(task) = &pause.task
            && self.task(task).is_some_and(|t| !t.closed() && !t.superseded)
        {
            records.extend(self.retire_open(task));
            tasks.push(task.clone());
        }
        records.push(JobRecord::Resume { job: self.job, tasks });
        records
    }

    /// The end of the job, once every stage has its end (or the job was cancelled).
    pub fn job_end(&self) -> Option<JobRecord> {
        let done = self.cancelled || self.stages.iter().all(|s| s.end.is_some());
        (!self.ended && done && !self.attempts.values().any(|a| self.may_still_end(a)))
            .then_some(JobRecord::JobEnd { job: self.job })
    }

    /// An attempt with no end that still counts: not retired, and its task has no end and is
    /// not superseded. A committed completion closes the door for the other attempts of its
    /// task, also with no retirement record (plans/fv/jobs.md §4.3 "Logical task, variant,
    /// attempt"): a lost attempt of an earlier epoch never holds the job open after another
    /// attempt committed.
    fn may_still_end(&self, a: &AttemptState) -> bool {
        a.open() && self.task(&a.task).is_some_and(|t| !t.closed() && !t.superseded)
    }

    /// The status of the job result (plans/plan.md §3.5): `cancelled`, else `paused`, else
    /// `failed` for a terminal stage end, else `partial`, else `ok`; `running` before its end.
    pub fn status(&self) -> JobStatus {
        if self.cancelled {
            return JobStatus::Cancelled;
        }
        if self.pause.is_some() {
            return JobStatus::Paused;
        }
        if !self.ended {
            return JobStatus::Running;
        }
        let ends = self.stages.iter().filter_map(|s| s.end.as_ref());
        let mut status = JobStatus::Ok;
        for e in ends {
            match e {
                StageOutcome::Ok { .. } => {}
                StageOutcome::Partial { .. } => status = status.max(JobStatus::Partial),
                _ => status = JobStatus::Failed,
            }
        }
        status
    }
}

/// The status of a job result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Ok,
    Partial,
    Running,
    Failed,
    Paused,
    Cancelled,
}

/// What `room` leaves of each resource beside `take` (its GPU lease memory as it is).
fn less(room: &Resources, take: &Resources) -> Resources {
    Resources {
        cpu: room.cpu.saturating_sub(take.cpu),
        memory: room.memory.saturating_sub(take.memory),
        scratch: room.scratch.saturating_sub(take.scratch),
        gpu: room.gpu.saturating_sub(take.gpu),
        gpu_memory: room.gpu_memory.saturating_sub(take.gpu_memory),
        ..*room
    }
}

/// The own time in ms of a task on `variant` for the speed rule ([`JobState::cpu_instead`]):
/// its measured time (`times.ms`) less the wait for the device that its class measured
/// ([`PassTimes::device`]; a GPU variant measured beside other GPU tasks held that wait in its
/// time, and the rule counts the wait apart), or else the own time of a variant of the other kind
/// (a CPU variant for a GPU one, a GPU variant for a CPU one) by the ratio of CPU to GPU time that
/// its kind declares ([`TaskSpec::cpu_per_gpu_milli`]); `None` when neither gives one.
fn own_ms(spec: &TaskSpec, variant: u32, times: &PassTimes<'_>) -> Option<f64> {
    let on_gpu = |v: u32| spec.profile_of(v) != CPU_PROFILE;
    let measured = |v: u32| {
        let wait = if on_gpu(v) { (times.device)(spec, v).map_or(0.0, |d| d.wait_ms) } else { 0.0 };
        (times.ms)(spec, v).map(|ms| (ms - wait).max(0.0))
    };
    measured(variant).or_else(|| {
        if spec.cpu_per_gpu_milli == 0 {
            return None;
        }
        let ratio = f64::from(spec.cpu_per_gpu_milli) / 1000.0;
        let gpu = on_gpu(variant);
        let other = (0..spec.variants).filter(|o| on_gpu(*o) != gpu).find_map(measured)?;
        Some(if gpu { other / ratio } else { other * ratio })
    })
}

/// The device use of a task on a GPU variant, as its class measured it: the wait for the device
/// and the time it held the device, in ms (worker/src/device.rs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceTime {
    pub wait_ms: f64,
    pub held_ms: f64,
}

/// The times a grant pass holds room by ([`JobState::grant_pass`]).
pub struct PassTimes<'a> {
    /// The measured time in ms of a task on one of its variants; `None`: not measured.
    pub ms: &'a dyn Fn(&TaskSpec, u32) -> Option<f64>,
    /// The time in ms that an attempt in flight has run; `None`: not known.
    pub ran: &'a dyn Fn(AttemptId) -> Option<f64>,
    /// The measured device use of a task on a GPU variant; `None`: not measured.
    pub device: &'a dyn Fn(&TaskSpec, u32) -> Option<DeviceTime>,
}

impl std::fmt::Debug for PassTimes<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PassTimes")
    }
}

/// The grants of one pass, and the room it holds for the first task that waits
/// ([`JobState::grant_pass`]): a speed-rule grant after the pass ([`JobState::cpu_instead`])
/// takes only what is left beyond it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GrantPass {
    pub grants: Vec<JobRecord>,
    pub held: Option<Resources>,
}

/// The CPU slots of a pass by stage (pxc-mve9): what the stages hold, and which want slots
/// ([`JobState::cpu_shares`]).
struct CpuShares<'a> {
    /// The share of the node that each stage that wants slots keeps against the grants of the
    /// others beyond their least ([`least_share`]).
    share: u32,
    wanting: Vec<&'a str>,
    held: BTreeMap<&'a str, u32>,
}

impl<'a> CpuShares<'a> {
    fn hold(&mut self, stage: &'a str, cpu: u32) {
        let h = self.held.entry(stage).or_default();
        *h = h.saturating_add(cpu);
    }

    fn release(&mut self, stage: &str, cpu: u32) {
        if let Some(h) = self.held.get_mut(stage) {
            *h = h.saturating_sub(cpu);
        }
    }

    /// The free slots that a grant of `stage` beyond its least leaves: for each other stage that
    /// wants slots, its share less what it holds.
    fn room(&self, stage: &str) -> u32 {
        self.wanting
            .iter()
            .filter(|s| **s != stage)
            .map(|s| self.share.saturating_sub(self.held.get(s).copied().unwrap_or(0)))
            .fold(0, u32::saturating_add)
    }
}
