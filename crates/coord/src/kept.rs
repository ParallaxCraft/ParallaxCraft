//! What the coordinator keeps of each job in memory (plans/fv/jobs.md §4.6 "Journal"; pxc-79nw).
//!
//! The state of a large job is tens of megabytes (gopro-415: 57 MiB, most of it the key material
//! of its batches' items), and a job whose app was killed stays in the project until someone
//! resumes or cancels it. So the coordinator holds whole only the job it runs and the newest one.
//! Every other job rests: its [`JobHead`], what clean-up must know of it, and the sizes it
//! counted stay; its tasks and attempts are read again from its own records when a caller asks
//! for the whole state ([`Coordinator::job`]), for example to resume it. A record that is
//! written for a resting job is applied to the state read again, never to the head.

use std::borrow::Cow;
use std::sync::OnceLock;

use parallaxcraft_jobs::{
    FailurePolicy, JobId, JobRecord, JobState, JobStatus, StageOutcome, StageSpec, StageState,
};
use parallaxcraft_project::{Log, Project, Stream};
use parallaxcraft_types::ContentHash;

use crate::{CoordError, Coordinator};

/// The sizes that a job counted, as the front end's [`MeasureSizes`] gives them.
pub type Sizes = Vec<Option<f64>>;

/// Measures the sizes of a job from its whole state (the engine's: what its time estimate of a
/// later job takes from an earlier one). The coordinator keeps them for a resting job.
pub type MeasureSizes = fn(&JobState) -> Sizes;

/// A job without its tasks and attempts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobHead {
    pub job: JobId,
    pub request_id: String,
    pub request_hash: ContentHash,
    /// The pinned revision.
    pub revision: ContentHash,
    pub policy: FailurePolicy,
    pub status: JobStatus,
    pub cancelled: bool,
    pub ended: bool,
    /// The stages, in request order.
    pub stages: Vec<StageHead>,
}

/// A stage without its tasks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageHead {
    pub spec: StageSpec,
    /// The newest plan generation (0: not planned).
    pub generation: u32,
    /// Planning has ended.
    pub complete: bool,
    pub end: Option<StageOutcome>,
    pub key: Option<ContentHash>,
    /// The job and step whose result the stage reuses.
    pub reuse: Option<(JobId, String)>,
}

impl JobHead {
    fn of(state: &JobState) -> Self {
        let stage = |s: &StageState| StageHead {
            spec: s.spec.clone(),
            generation: s.generation,
            complete: s.complete,
            end: s.end.clone(),
            key: s.key,
            reuse: s.reuse.as_ref().map(|r| (r.job, r.stage.clone())),
        };
        Self {
            job: state.job,
            request_id: state.request_id.clone(),
            request_hash: state.request_hash,
            revision: state.revision,
            policy: state.policy,
            status: state.status(),
            cancelled: state.cancelled,
            ended: state.ended,
            stages: state.stages.iter().map(stage).collect(),
        }
    }

    /// A stage by id.
    pub fn stage(&self, id: &str) -> Option<&StageHead> {
        self.stages.iter().find(|s| s.spec.id == id)
    }
}

/// One job of the coordinator.
pub(crate) enum Kept {
    Whole(Box<JobState>),
    Resting(Box<Resting>),
}

/// A job that does not run here. Nothing of it changes while it rests.
pub(crate) struct Resting {
    head: JobHead,
    /// [`JobState::live_artifacts`].
    live: Box<[ContentHash]>,
    /// [`JobState::released_layers`].
    released: Box<[ContentHash]>,
    sizes: Sizes,
    /// Its whole state, once a caller asked for it; dropped when a job runs next.
    whole: OnceLock<Box<JobState>>,
}

impl Kept {
    pub(crate) fn resting(state: &JobState, measure: MeasureSizes) -> Self {
        Kept::Resting(Box::new(Resting {
            head: JobHead::of(state),
            live: state.live_artifacts().into(),
            released: state.released_layers().into(),
            sizes: measure(state),
            whole: OnceLock::new(),
        }))
    }

    pub(crate) fn head(&self) -> Cow<'_, JobHead> {
        match self {
            Kept::Whole(state) => Cow::Owned(JobHead::of(state)),
            Kept::Resting(r) => Cow::Borrowed(&r.head),
        }
    }

    /// The whole state, when it is in memory.
    pub(crate) fn whole(&self) -> Option<&JobState> {
        match self {
            Kept::Whole(state) => Some(state),
            Kept::Resting(r) => r.whole.get().map(Box::as_ref),
        }
    }

    pub(crate) fn ended(&self) -> bool {
        match self {
            Kept::Whole(state) => state.ended,
            Kept::Resting(r) => r.head.ended,
        }
    }

    pub(crate) fn revision(&self) -> ContentHash {
        match self {
            Kept::Whole(state) => state.revision,
            Kept::Resting(r) => r.head.revision,
        }
    }

    fn request_id(&self) -> &str {
        match self {
            Kept::Whole(state) => &state.request_id,
            Kept::Resting(r) => &r.head.request_id,
        }
    }

    pub(crate) fn live_artifacts(&self) -> Cow<'_, [ContentHash]> {
        match self {
            Kept::Whole(state) => Cow::Owned(state.live_artifacts()),
            Kept::Resting(r) => Cow::Borrowed(&r.live),
        }
    }

    pub(crate) fn released_layers(&self) -> Cow<'_, [ContentHash]> {
        match self {
            Kept::Whole(state) => Cow::Owned(state.released_layers()),
            Kept::Resting(r) => Cow::Borrowed(&r.released),
        }
    }
}

/// The state of `job` from its records in `log`; `None`: it has none.
pub(crate) fn read_job(project: &Project, log: &Log, job: JobId) -> Result<Option<JobState>, CoordError> {
    let mut state: Option<JobState> = None;
    project.read_log(log, &Stream::of_job(job.0), &mut |_, record: JobRecord| {
        if record.job() != job {
            return Err(CoordError::Record(format!(
                "a record of job {} in the folder of job {job}",
                record.job()
            )));
        }
        match &mut state {
            Some(state) => state.apply(&record)?,
            None => state = Some(JobState::created(&record)?),
        }
        Ok(())
    })?;
    Ok(state)
}

impl Coordinator {
    /// The whole state of a job. A resting job is read again from its records, and stays in
    /// memory until a job runs next.
    pub fn job(&self, id: JobId) -> Result<&JobState, CoordError> {
        match self.jobs.get(&id).ok_or(CoordError::NoJob(id))? {
            Kept::Whole(state) => Ok(state),
            Kept::Resting(r) => match r.whole.get() {
                Some(state) => Ok(state),
                None => {
                    let state = self.read_again(id)?;
                    Ok(r.whole.get_or_init(|| state))
                }
            },
        }
    }

    /// Gives the whole state of a job to `visit`. A resting job is read again for it and not
    /// kept: a reader of many jobs holds one at a time.
    pub fn visit<R>(&self, id: JobId, visit: impl FnOnce(&JobState) -> R) -> Result<R, CoordError> {
        match self.jobs.get(&id).ok_or(CoordError::NoJob(id))?.whole() {
            Some(state) => Ok(visit(state)),
            None => Ok(visit(&*self.read_again(id)?)),
        }
    }

    fn read_again(&self, id: JobId) -> Result<Box<JobState>, CoordError> {
        let _read = tracing::info_span!("coord.read_job", job = id.0).entered();
        let log = self.project.log()?;
        read_job(&self.project, &log, id)?.map(Box::new).ok_or(CoordError::NoJob(id))
    }

    /// Makes a resting job whole: before a record of it is written, so that the state read again
    /// does not hold the record that is applied to it next.
    pub(crate) fn wake(&mut self, id: JobId) -> Result<(), CoordError> {
        let Some(Kept::Resting(r)) = self.jobs.get_mut(&id) else { return Ok(()) };
        let state = match r.whole.take() {
            Some(state) => state,
            None => self.read_again(id)?,
        };
        self.jobs.insert(id, Kept::Whole(state));
        Ok(())
    }

    /// Lets a job rest: nothing of it is in memory but what [`Resting`] keeps.
    pub(crate) fn rest(&mut self, id: JobId) {
        match self.jobs.get_mut(&id) {
            Some(Kept::Resting(r)) => drop(r.whole.take()),
            Some(kept) => {
                if let Kept::Whole(state) = kept {
                    *kept = Kept::resting(state, self.measure);
                }
            }
            None => {}
        }
    }

    /// Lets every job but `job` rest.
    pub(crate) fn rest_others(&mut self, job: JobId) {
        let others: Vec<JobId> = self.jobs.keys().copied().filter(|id| *id != job).collect();
        for id in others {
            self.rest(id);
        }
    }

    /// Whether the stage of a job has its end; `None`: there is no such job or stage.
    pub(crate) fn stage_ended(&self, job: JobId, stage: &str) -> Option<bool> {
        Some(match self.jobs.get(&job)? {
            Kept::Whole(state) => state.stage(stage)?.end.is_some(),
            Kept::Resting(r) => r.head.stage(stage)?.end.is_some(),
        })
    }

    /// The jobs without their tasks, by id (the order they were made in).
    pub fn jobs(&self) -> impl DoubleEndedIterator<Item = Cow<'_, JobHead>> {
        self.jobs.values().map(Kept::head)
    }

    /// A job without its tasks.
    pub fn head(&self, id: JobId) -> Option<Cow<'_, JobHead>> {
        self.jobs.get(&id).map(Kept::head)
    }

    /// The sizes that a job counted ([`MeasureSizes`]).
    pub fn sizes(&self, id: JobId) -> Option<Sizes> {
        self.jobs.get(&id).map(|kept| match kept {
            Kept::Whole(state) => (self.measure)(state),
            Kept::Resting(r) => r.sizes.clone(),
        })
    }

    /// The job of a request id, if one was created.
    pub fn job_of_request(&self, request_id: &str) -> Option<Cow<'_, JobHead>> {
        self.jobs.values().find(|j| j.request_id() == request_id).map(Kept::head)
    }

    /// Whether the job was cancelled (not: there is no such job).
    pub(crate) fn is_cancelled(&self, job: JobId) -> bool {
        self.head(job).is_some_and(|j| j.cancelled)
    }

    /// How many jobs are in memory whole (a test of what a load keeps).
    pub fn whole_jobs(&self) -> usize {
        self.jobs.values().filter(|j| j.whole().is_some()).count()
    }
}
