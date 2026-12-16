//! The interface between the coordinator and the worker of one workstation (plans/fv/jobs.md
//! §4.2): the local execution interface, with no discovery and no LAN. An injected interface,
//! so the job logic has no transport of its own.

use parallaxcraft_types::{ContentHash, Resources};

use crate::record::{AttemptEnd, AttemptId, JobId, TaskSpec};

/// A granted attempt, sent to the worker after its grant is durable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment {
    pub job: JobId,
    pub attempt: AttemptId,
    pub spec: TaskSpec,
    /// The bound inputs: plan-time inputs, then the outputs of the tasks it reads.
    pub inputs: Vec<ContentHash>,
    /// The reservation of the granted variant: the worker admits the task only when it fits.
    pub resources: Resources,
    /// The granted variant: its execution profile is `spec.profile_of(variant)`.
    pub variant: u32,
    /// Of a GPU variant: the device of its grant, one line (plans/fv/jobs.md §4.7 "GPU slots":
    /// on a node with several GPUs, the slot it runs on); `None`: the run's one GPU.
    pub device: Option<String>,
}

impl Assignment {
    /// The attempt name, unique in the project (temporary names, runner messages).
    pub fn name(&self) -> String {
        format!("j{}-a{}", self.job, self.attempt)
    }
}

/// The end of an attempt as the worker reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finished {
    pub job: JobId,
    pub attempt: AttemptId,
    pub end: AttemptEnd,
    /// What the attempt used, as its runner measured it; `None` when nothing was measured
    /// (an attempt that never ran, a stopped runner). A run report only: no decision reads it.
    pub usage: Option<Usage>,
}

/// The measured use of one attempt (plans/fv/platform.md §3.10 rule 7; plans/speed.md §S7).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Wall time of the task in its runner, in milliseconds.
    pub wall_ms: u64,
    /// CPU time of the runner process during the task (all its threads), in milliseconds;
    /// `None` where it cannot be measured (tasks in threads of the host, no process clock).
    pub cpu_ms: Option<u64>,
    /// GPU time of the task (the device's time of its GPU passes, else their pass time), in
    /// milliseconds; `None` for a task that ran no GPU variant.
    pub gpu_ms: Option<u64>,
    /// Of `gpu_ms`, the pass time of the loops the device did not time (no timestamp queries).
    pub gpu_pass_ms: Option<u64>,
    /// The execution profile of the variant that ran (`cpu`, `gpu:gpu`).
    pub variant: Option<String>,
    /// Bytes the task read: artifacts from the store (whole reads and chunks) and source files.
    pub read_bytes: u64,
    /// Bytes the task published to the store.
    pub written_bytes: u64,
    /// The peak resident memory of the runner process during the task, in bytes: the
    /// process's high-water mark reset when the task starts, so it is never another task's
    /// peak (plans/fv/platform.md §3.10 rule 7). It holds what the runner kept from before
    /// (its warm device, its code). `None` where the high-water mark cannot be reset (tasks in
    /// threads of the host, a platform without the reset).
    pub peak_memory_bytes: Option<u64>,
    /// The resident memory of the runner when the task started (its high-water mark just after
    /// the reset): what `peak_memory_bytes` holds from before the task. `None` with no peak.
    pub base_memory_bytes: Option<u64>,
    /// The memory that the attempt reserved (its worker fills it in); `None`: not known.
    pub reserved_memory_bytes: Option<u64>,
    /// The runner start-up that this attempt paid, in milliseconds: the start of a new runner
    /// process (before the task; not in `wall_ms`), and the opening of the device and the first
    /// compilation of pipelines (inside `wall_ms`). `None` when it paid none: it is reported
    /// apart so it never hides in a stage's compute time.
    pub startup_ms: Option<u64>,
    /// The attempt was the first of a runner process started for it (its start is in
    /// `startup_ms`).
    pub runner_started: bool,
    /// The file work of the task (`parallaxcraft_store::io_counts`): files it created, the
    /// flushes of files and folders with their time, and all its time in file work (creations,
    /// folders, reads, writes, flushes, publications), summed over its threads. Zero where it was
    /// not measured (tasks in threads of the host).
    pub files_created: u64,
    pub syncs: u64,
    pub sync_ms: u64,
    pub io_ms: u64,
    /// The time the task waited for the device and the time it held it, in milliseconds
    /// (worker/src/device.rs): 0 for a task that never took the device. The speed rule counts
    /// the holds of the GPU tasks ahead as the wait of a task, and its own time without its wait
    /// (plans/fv/jobs.md §4.7, pxc-4d3d).
    pub device_wait_ms: u64,
    pub device_ms: u64,
}

/// What a wait with a time limit gives.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(clippy::large_enum_variant, reason = "a wait's value, moved once and never kept in a collection")]
pub enum Waited {
    /// The end of an attempt.
    Finished(Finished),
    /// No attempt runs.
    Idle,
    /// The time ran out; the attempts run on.
    TimedOut,
}

/// Runs attempts.
pub trait Executor {
    /// The number of attempts it can take now.
    fn free_slots(&self) -> usize;
    /// The full budget of the node, which a task must fit to run at all; `None`: no budget.
    fn budget(&self) -> Option<Resources> {
        None
    }
    /// The free resources now: the budget less the reservations of the whole workstation;
    /// `None`: no budget.
    fn free(&self) -> Option<Resources> {
        None
    }
    /// What is free now of each GPU slot of a node with several GPUs (plans/fv/jobs.md §4.7 "GPU
    /// slots"), by its device line: its places and GPU memory less the reservations of the
    /// workstation on it. Empty: one GPU or none, which [`Executor::free`] describes.
    fn free_devices(&self) -> Vec<(String, Resources)> {
        Vec::new()
    }
    /// The reservations that other processes of the workstation hold now, one line each (who
    /// holds what): what a run waits for when its ready work does not fit the free resources.
    fn held_elsewhere(&self) -> Vec<String> {
        Vec::new()
    }
    /// Why the free memory is less than the budget leaves now, when it is: other programs of
    /// the machine use it (a person reads it beside a wait for memory).
    fn memory_note(&self) -> Option<String> {
        None
    }
    /// Starts the attempts of one pass: what a start needs to be durable is made so in one step
    /// for all of them.
    fn start(&self, assignments: Vec<Assignment>);
    /// Waits for the next end of a started attempt; `None` when none is running.
    fn wait(&self) -> Option<Finished>;
    /// Waits at most `timeout` for the next end of a started attempt, so the caller can act on
    /// a control request while attempts run. A zero `timeout` does not wait: it gives an end
    /// that is already there (the coordinator settles those together).
    fn wait_for(&self, timeout: std::time::Duration) -> Waited;
    /// Asks the runner of an attempt to stop (a cancel or a retirement). The attempt still
    /// reports an end.
    fn stop(&self, job: JobId, attempt: AttemptId);
}
