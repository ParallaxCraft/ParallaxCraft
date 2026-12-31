#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The job system's rules (plans/fv/platform.md §3.3 row `parallaxcraft-jobs`; plans/fv/jobs.md
//! §4.3, §4.6; plans/plan.md §4.3): the job graph, leases, the retry and failure rules. Pure
//! logic: no IO, no clock, no transport. The coordinator (`parallaxcraft-coord`) makes the
//! records durable through the project sequencer and applies them here.
//!
//! - [`record`]: the typed records of `jobs/<id>/{state,plans,attempts}/`.
//! - [`JobState`]: the fold of a job's records, and the decisions on it: which attempt may
//!   commit (at most one commit per logical task), the grants, the end of a task that used its
//!   budget (split a batch before a skip; skip only a one-item task with a declared stable
//!   input error; otherwise pause), resource variants, lost attempts, cancel, resume, and the
//!   stage ends that pass on.
//! - Chains of segments (plans/fv/jobs.md §4.3): the addition of segment k + 1 after a
//!   committed `continue`, once, also on replay; a dependency on a chain binds its end state.
//! - Declared terminal task outcomes (`unrepresentable`): a terminal end of the stage.
//! - Stage reuse (plans/fv/jobs.md §4.3): the stage key of the first plan round, and the
//!   `reuse` record that takes the place of a plan. The keys themselves and the completion
//!   records are the coordinator's (`parallaxcraft-coord::cache`): this crate does no hashing.
//! - Cache hits and repairs (plans/fv/jobs.md §4.3 "Lookup over variants", §4.5 rule 5): the
//!   `hit` record that gives a task the result of a checked binding; the plan generation that
//!   computes an unavailable result of the job again (`redo_of`), and the one that supersedes
//!   the consumers when the repair gives another hash (also the later segments of a chain).
//!
//! Not yet here: item keys (M1-07).

mod exec;
pub mod record;
mod state;

pub use exec::{Assignment, Executor, Finished, Usage, Waited};
pub use record::{
    AttemptEnd, AttemptId, BlockReason, CPU_PROFILE, FailurePolicy, ItemRef, JobId, JobRecord,
    LEAST_CPU_SHARE, PauseReason, RecordPart, ResourceClass, Segment, StageOutcome, StageSpec, TaskId,
    TaskSpec, TaskStats, least_cpu, least_share,
};
pub use state::{
    AttemptState, CPU_STANDS_IN_MILLI, Commit, DeviceTime, GrantPass, INVALID_RESULT, JobState, JobStatus,
    LOST_LIMIT, MEMORY_END_LIMIT, NODE_SIDE_LIMIT, Named, PassTimes, Pause, RETRY_LIMIT, Refusal, Report,
    Reused, StageState, StateError, TaskState,
};
