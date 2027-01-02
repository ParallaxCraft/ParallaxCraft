#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The worker of one workstation (plans/fv/jobs.md §4.2 "Worker"; plans/fv/platform.md §3.9):
//! it runs granted attempts and reports their ends.
//!
//! - [`Worker::processes`]: native tasks run in runner processes (`parallaxcraft-cli runner`
//!   of the same build), one per slot, started when first needed and kept across tasks. The
//!   worker holds the only writing end of each runner's input pipe (Rust opens child pipes
//!   close-on-exec, so no other child inherits it); a runner ends when the pipe closes, also
//!   when the worker dies. The worker checks the protocol and build of a runner before it
//!   gives it a task. A runner that stops gives one failed attempt (a node-side resource end).
//! - [`RunnerPool`]: the worker of runner processes kept between jobs, so its runners live
//!   across jobs (plans/fv/platform.md §3.6 "Warm runners"): a runner keeps its GPU device and
//!   compiled pipelines, and the next job pays no process start or device opening.
//! - [`Worker::threads`]: tasks in threads of this process. Only tests use it (§3.9: "Only
//!   tests ... run tasks in threads").
//! - [`runner_main`]: the runner side.
//!
//! A runner never gets write authority over the project: it writes artifacts to the store
//! under temporary names of its attempt; the host decides whether a result commits.
//!
//! [`admission`]: a task starts only when its reservation fits the free resources of the
//! workstation; the reservation is recorded with its runner's identity before the runner gets
//! the task, and ends only with the attempt's end from its runner (not at a cancel or a
//! retirement). A grant that does not fit goes back with `no_fit`, not counted.

pub mod admission;
pub mod confine;
pub mod device;
mod memory;
pub mod sampler;
mod usage;

use std::collections::BTreeMap;
use std::io::{BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cap_std::ambient_authority;
use cap_std::fs::Dir;
use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_gpu::runner::{GpuTime, Runner as GpuRunner};
use parallaxcraft_jobs::{
    Assignment, AttemptEnd, AttemptId, BlockReason, Executor, Finished, JobId, ResourceClass, Usage, Waited,
};
use parallaxcraft_pipeline::task::{GpuLease, GpuMemory, TaskEnv, TaskFailure, TaskInput};
use parallaxcraft_proto::{
    FromRunner, KeptRoot, MAX_LINE, Outcome, RUNNER_PROTOCOL, TaskMessage, ToRunner, read_line, write_line,
};
use parallaxcraft_store::io_counts;
use parallaxcraft_store::scratch::ScratchCache;
use parallaxcraft_store::{ArtifactStore, LocalFolder, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, Resources};

pub use admission::{
    Admission, GpuSlot, Holding, LiveMemory, MachineMemory, ProcessIdentity, Reservation, Vouch, Workstation,
};
pub use parallaxcraft_proto::Scratch;

/// The CPU slots of this workstation: its cores (plans/speed.md §S5), lowered by the node setting
/// [`admission::SLOTS_SETTING_VARIABLE`]. A task uses as many of them as its reservation holds;
/// the runners together never use more.
pub fn default_slots() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    match admission::slots_setting() {
        Ok(Some(n)) => cores.min(n),
        Ok(None) | Err(_) => cores,
    }
}

/// The scratch cache of a worker (plans/fv/platform.md §3.10 rule 6): `PARALLAXCRAFT_SCRATCH`
/// names its folder, or is `off`; unset, `default_dir` (the platform cache folder for the
/// runner processes; none for tests in threads). Its size follows its disk
/// ([`ScratchCache::open_on_disk`]); `PARALLAXCRAFT_SCRATCH_GIB` sets its limit and
/// `PARALLAXCRAFT_SCRATCH_RESERVE_GIB` the free space it leaves on the disk, in GiB. No result
/// depends on it.
pub fn scratch_setting(default_dir: Option<PathBuf>) -> Option<Scratch> {
    let given = GIVEN_SCRATCH.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let path =
        match (given.as_ref().and_then(|g| g.folder.clone()), std::env::var_os("PARALLAXCRAFT_SCRATCH")) {
            (Some(folder), _) => folder,
            (None, Some(v)) if v == "off" => return None,
            (None, Some(v)) if !v.is_empty() => PathBuf::from(v),
            _ => default_dir?,
        };
    let gib = |name: &str| {
        std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|g| g.saturating_mul(1 << 30))
    };
    Some(Scratch {
        path: path.to_string_lossy().into_owned(),
        limit: given.and_then(|g| g.limit).or_else(|| gib("PARALLAXCRAFT_SCRATCH_GIB")),
        reserve: gib("PARALLAXCRAFT_SCRATCH_RESERVE_GIB"),
    })
}

/// The scratch cache setting a front end gives this process (the GUI's Preferences, "Storage
/// and cache"): its folder and its size limit in bytes, each holding over its variable of
/// [`scratch_setting`]; `None` leaves that one to the variable and the default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScratchGiven {
    pub folder: Option<PathBuf>,
    pub limit: Option<u64>,
}

static GIVEN_SCRATCH: Mutex<Option<ScratchGiven>> = Mutex::new(None);

/// Gives this process its scratch cache setting; the next engine opened takes it.
pub fn set_scratch_setting(given: Option<ScratchGiven>) {
    *GIVEN_SCRATCH.lock().unwrap_or_else(PoisonError::into_inner) = given;
}

/// The scratch caches that this process opened, by setting.
static OPENED: Mutex<Vec<(Scratch, Arc<ScratchCache>)>> = Mutex::new(Vec::new());

/// What the scratch cache of a setting did in this process (tasks in threads: the whole job).
pub fn scratch_stats(setting: &Scratch) -> Option<parallaxcraft_store::scratch::ScratchStats> {
    let opened = OPENED.lock().ok()?;
    opened.iter().find(|(s, _)| s == setting).map(|(_, c)| c.stats())
}

/// The scratch cache of this process for a setting: opened once and kept, as a warm runner keeps
/// it across tasks. A folder that cannot be opened gives no cache (the task computes all).
fn scratch_cache(setting: &Scratch) -> Option<Arc<ScratchCache>> {
    let mut opened = OPENED.lock().ok()?;
    if let Some((_, cache)) = opened.iter().find(|(s, _)| s == setting) {
        return Some(cache.clone());
    }
    match ScratchCache::open_on_disk(std::path::Path::new(&setting.path), setting.limit, setting.reserve) {
        Ok(cache) => {
            let cache = Arc::new(cache);
            opened.push((setting.clone(), cache.clone()));
            Some(cache)
        }
        Err(e) => {
            eprintln!("worker: no scratch cache in {}: {e}", setting.path);
            None
        }
    }
}

/// The build that a runner must have.
pub const BUILD: &str = concat!(env!("CARGO_PKG_NAME"), " ", env!("CARGO_PKG_VERSION"));

/// How a runner process is started: the program of this installation and its arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunnerCommand {
    pub program: PathBuf,
    pub args: Vec<String>,
}

/// The environment of a task.
struct Env {
    store: usage::Counted<LocalFolder>,
    scope: TempScope,
    cancel: Arc<AtomicBool>,
    /// The kept read roots of the job ([`confine`]); empty: the user's rights.
    confine: Vec<KeptRoot>,
    /// The kept write roots of the job; `None`: the user's rights.
    confine_write: Option<Vec<KeptRoot>>,
    scratch: Option<Arc<ScratchCache>>,
    /// The run's `gpu` setting, for a GPU variant.
    gpu: String,
    /// The statistics of the attempt ([`TaskEnv::count`]).
    stats: Mutex<BTreeMap<String, u64>>,
    /// The GPU time of the task, from the runners it was given.
    gpu_clock: Arc<GpuClock>,
    /// The lock file of the device ([`device`]); `None`: the flag of this process only.
    gpu_lock: Option<PathBuf>,
    /// The device while the task holds it ([`TaskEnv::gpu`]).
    held: Mutex<Weak<Held>>,
    /// The device's lease memory while the task holds it ([`TaskEnv::gpu_memory`]).
    memory: Mutex<Weak<MemoryHeld>>,
    /// The task's kind keeps its device buffers only under the lease
    /// (`TaskKind::gpu_memory_under_lease`): each lease of the device also holds the lease memory.
    lease_memory: bool,
    /// The task kind, named on its holds of the device in a trace.
    kind: String,
    /// The task holds one place of the device beside another depth task
    /// ([`device::DeviceHold::take`]): its kind shares the device, and the control of the depth
    /// tasks per GPU is 2.
    shares_device: bool,
}

/// The device held by a task: when its last lease drops, the runner's idle buffers go and the
/// device goes to the next task (in this order: the fields drop after `drop`). Within a hold of
/// the lease memory the buffers stay for the task's next device part (they are its lease
/// memory), and go when the memory does.
struct Held {
    runner: Arc<GpuRunner>,
    /// The task's clock, told the time of the hold when it ends, and when the hold began.
    clock: Arc<GpuClock>,
    since: Instant,
    _device: device::DeviceHold,
    /// The lease memory the lease holds, for a kind whose device buffers live under the lease.
    memory: Option<Arc<MemoryHeld>>,
    /// The hold in a trace: a span from the take to the release, never entered.
    _span: tracing::Span,
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.memory.is_none() {
            self.runner.trim();
        }
        self.clock.device(Duration::ZERO, self.since.elapsed());
    }
}

/// The device's lease memory held by a task ([`TaskEnv::gpu_memory`]): when its last holder
/// drops, the runner's idle buffers go and the next lease-memory task may make its own (in this
/// order).
struct MemoryHeld {
    runner: Arc<GpuRunner>,
    _memory: device::DeviceHold,
    _span: tracing::Span,
}

impl Drop for MemoryHeld {
    fn drop(&mut self) {
        self.runner.trim();
    }
}

/// The GPU time of one task (plans/speed.md §S7): the GPU time of the warm runners it was
/// given, from the moment each was given ([`GpuRunner::gpu_time`]: device time where the device
/// timed a pass loop, else its pass time). A runner process runs one
/// task at a time, so the difference is the task's.
#[derive(Debug, Default)]
struct GpuClock {
    inner: Mutex<GpuClockState>,
}

#[derive(Debug, Default)]
struct GpuClockState {
    /// The runner given last, with its pass time and its compile time when it was given first.
    current: Option<(Arc<GpuRunner>, GpuTime, Duration)>,
    /// The time of runners given earlier in the task (a device opened again).
    before: GpuTime,
    /// The start-up the task paid: devices it opened, and pipelines compiled by runners given
    /// earlier in the task.
    startup: Duration,
    /// The task paid start-up (opened a device or compiled a pipeline).
    paid: bool,
    given: bool,
    /// The time the task waited for the device and held it ([`device::DeviceHold`]).
    device_wait: Duration,
    device_held: Duration,
}

impl GpuClock {
    /// The task was given `runner`, which it opened (`opened`: the time that took) or found warm.
    fn given(&self, runner: &Arc<GpuRunner>, opened: Option<Duration>) {
        let mut s = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        s.given = true;
        if let Some(open) = opened {
            s.startup += open;
            s.paid = true;
        }
        if s.current.as_ref().is_some_and(|(r, ..)| Arc::ptr_eq(r, runner)) {
            return;
        }
        // Another runner: the old one ran its last pass of this task; it is let go.
        if let Some((old, start, compiled)) = s.current.take() {
            s.before = s.before + old.gpu_time().since(start);
            s.startup += old.compile_time().saturating_sub(compiled);
        }
        s.current = Some((Arc::clone(runner), runner.gpu_time(), runner.compile_time()));
    }

    /// Adds a wait for the device and a time the task held it.
    fn device(&self, waited: Duration, held: Duration) {
        let mut s = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        s.device_wait += waited;
        s.device_held += held;
    }

    /// The time the task waited for the device and held it, in milliseconds.
    fn device_millis(&self) -> (u64, u64) {
        let s = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (millis(s.device_wait), millis(s.device_held))
    }

    /// The runner start-up this task paid, in milliseconds (plans/fv/platform.md §3.10 rule 7):
    /// devices opened and pipelines compiled; `None` when it paid none.
    fn startup_ms(&self) -> Option<u64> {
        let s = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let compiled =
            s.current.as_ref().map_or(Duration::ZERO, |(r, _, c)| r.compile_time().saturating_sub(*c));
        let total = s.startup + compiled;
        (s.paid || !compiled.is_zero()).then(|| millis(total))
    }

    /// The GPU time so far, in milliseconds, and the part of it that is pass time; `None` when
    /// the task was given no runner.
    fn millis(&self) -> Option<(u64, u64)> {
        let s = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = s.current.as_ref().map_or(GpuTime::default(), |(r, start, _)| r.gpu_time().since(*start));
        let t = s.before + now;
        s.given.then(|| (millis(t.total), millis(t.pass)))
    }
}

/// The warm GPU runner of this process (plans/speed.md §S3 "Runner"; plans/fv/platform.md §3.6
/// "Warm runners"): opened by the first GPU attempt, kept with its device and compiled pipelines
/// while it stays usable, with the text of the setting it was opened for. Its idle buffers are
/// freed at the end of each attempt, so an idle runner keeps no GPU working memory but what a
/// kind keeps for its next task (none does now), which the runner reports
/// ([`kept_gpu_bytes`]) and the worker counts while it is idle ([`Worker::reclaim_kept_gpu`]).
static WARM_GPU: Mutex<Option<(String, Arc<GpuRunner>)>> = Mutex::new(None);

/// The warm runner of the device of `setting`, opened when there is none or it is not usable,
/// with the time the opening took when it was opened here.
fn warm_gpu(setting: &str) -> Result<(Arc<GpuRunner>, Option<Duration>), TaskFailure> {
    let mut slot = WARM_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((text, runner)) = slot.as_ref()
        && text == setting
        && runner.usable()
    {
        return Ok((Arc::clone(runner), None));
    }
    // The old device goes before a new one opens, with what kinds keep on it.
    *slot = None;
    parallaxcraft_pipeline::stages::forget_kept();
    let parsed: GpuSetting = setting
        .parse()
        .map_err(|e: parallaxcraft_gpu::setting::BadSetting| TaskFailure::DeviceUnavailable(e.to_string()))?;
    let opening = Instant::now();
    let _open = tracing::info_span!("gpu.open").entered();
    // The run's check found the device when the run started: a runner that cannot open it now
    // is in a state of its own (pxc-i42u: on Windows a DirectX 12 listing leaves out a GPU whose
    // test device its driver refuses in this process). The worker retires the runner on this end
    // ([`retires_runner`]): the next attempt opens the device in a new process.
    let runner = Arc::new(GpuRunner::open(&parsed).map_err(|e| {
        TaskFailure::DeviceUnavailable(format!(
            "{e} (in runner process {}; the run found the device when it started, a new runner process opens it \
             again)",
            std::process::id()
        ))
    })?);
    let opened = opening.elapsed();
    if let Some(fallback) = runner.fallback() {
        tracing::warn!(setting, "{fallback}");
    }
    *slot = Some((setting.to_string(), Arc::clone(&runner)));
    Ok((runner, Some(opened)))
}

/// After a GPU attempt: its buffers go, and a runner that is not usable any more is dropped
/// (the next GPU attempt opens the device again).
fn after_gpu_attempt() {
    let mut slot = WARM_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, runner)) = slot.as_ref() {
        runner.trim();
        if !runner.usable() {
            *slot = None;
            // What kinds keep on the lost device goes with it.
            parallaxcraft_pipeline::stages::forget_kept();
        }
    }
}

/// Frees the idle buffers of the warm GPU runner, if there is one.
fn trim_warm_gpu() {
    if let Some((_, runner)) = WARM_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
        runner.trim();
    }
}

/// The device bytes this process keeps for a later attempt: the buffers of the warm GPU runner
/// out of its pool after the attempt (its idle ones were freed).
fn kept_gpu_bytes() -> u64 {
    WARM_GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map_or(0, |(_, runner)| runner.held_bytes())
}

impl std::fmt::Debug for Env {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Env").field("scope", &self.scope).finish()
    }
}

impl TaskEnv for Env {
    fn store(&self) -> &dyn ArtifactStore {
        &self.store
    }
    fn scope(&self) -> &TempScope {
        &self.scope
    }
    fn source_root(&self, root: &str) -> Result<Dir, TaskFailure> {
        if !self.confine.is_empty() {
            return confine::open_source(&self.confine, root).map_err(TaskFailure::SourceUnreadable);
        }
        Dir::open_ambient_dir(root, ambient_authority())
            .map_err(|e| TaskFailure::SourceUnreadable(format!("the source folder {root}: {e}")))
    }
    fn export_folder(&self, folder: &std::path::Path) -> Result<Dir, TaskFailure> {
        if let Some(roots) = &self.confine_write {
            return confine::open_in_roots(
                roots,
                &confine::resolved(folder),
                "the destination folder",
                false,
            )
            .map_err(TaskFailure::Storage);
        }
        Dir::open_ambient_dir(folder, ambient_authority())
            .map_err(|e| TaskFailure::Storage(format!("the destination folder {}: {e}", folder.display())))
    }
    fn cancel(&self) -> &AtomicBool {
        &self.cancel
    }
    fn gpu(&self) -> Result<GpuLease, TaskFailure> {
        self.lease_until(None)?
            .ok_or_else(|| TaskFailure::DeviceLost("a wait for the device with no end ended".into()))
    }
    fn gpu_within(&self, patience: Duration) -> Result<Option<GpuLease>, TaskFailure> {
        self.lease_until(Some(Instant::now() + patience))
    }
    fn gpu_memory(&self) -> Result<GpuMemory, TaskFailure> {
        let memory = self
            .memory_until(None)?
            .ok_or_else(|| TaskFailure::DeviceLost("a wait for the lease memory with no end ended".into()))?;
        Ok(GpuMemory::new(memory))
    }
    fn gpu_runner(&self) -> Result<Arc<GpuRunner>, TaskFailure> {
        let (runner, opened) = warm_gpu(&self.gpu)?;
        self.gpu_clock.given(&runner, opened);
        Ok(runner)
    }
    fn scratch(&self) -> Option<&ScratchCache> {
        self.scratch.as_deref()
    }
    fn source_read(&self, bytes: u64) {
        self.store.add_read(bytes);
    }
    fn count(&self, name: &str, n: u64) {
        let mut stats = self.stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let counter = stats.entry(name.to_string()).or_default();
        *counter = counter.saturating_add(n);
    }
}

impl Env {
    /// The lease of [`TaskEnv::gpu`], waiting for the device until `until` at most (`None`: as
    /// long as it takes); `None` when another task still held it then.
    fn lease_until(&self, until: Option<Instant>) -> Result<Option<GpuLease>, TaskFailure> {
        let mut held = self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hold) = held.upgrade() {
            return Ok(Some(GpuLease::new(Arc::clone(&hold.runner), hold)));
        }
        // The runner first: opening a device (the first time in this process, most of a second)
        // runs no pass, so the GPU tasks in flight open theirs side by side; then the lease
        // memory of a kind that keeps its buffers under the lease, then the device (always in
        // this order: device::DeviceHold::take_memory_until).
        let runner = self.gpu_runner()?;
        let memory = match self.lease_memory {
            true => match self.memory_until(until)? {
                Some(m) => Some(m),
                None => return Ok(None),
            },
            false => None,
        };
        let waiting = Instant::now();
        let device = {
            let _wait = tracing::info_span!("gpu.wait").entered();
            device::DeviceHold::take_until(self.gpu_lock.as_deref(), &self.cancel, self.shares_device, until)?
        };
        let Some(device) = device else {
            self.gpu_clock.device(waiting.elapsed(), Duration::ZERO);
            return Ok(None);
        };
        let since = Instant::now();
        self.gpu_clock.device(since.duration_since(waiting), Duration::ZERO);
        let hold = Arc::new(Held {
            runner: Arc::clone(&runner),
            clock: Arc::clone(&self.gpu_clock),
            since,
            _device: device,
            memory,
            _span: tracing::info_span!("gpu.hold", kind = self.kind.as_str()),
        });
        *held = Arc::downgrade(&hold);
        Ok(Some(GpuLease::new(runner, hold)))
    }
}

impl Env {
    /// The lease memory of the device, held by this task ([`TaskEnv::gpu_memory`]), waiting until
    /// `until` at most; the same hold while the task holds it. The wait counts as a wait for the
    /// device.
    fn memory_until(&self, until: Option<Instant>) -> Result<Option<Arc<MemoryHeld>>, TaskFailure> {
        let mut memory = self.memory.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hold) = memory.upgrade() {
            return Ok(Some(hold));
        }
        let runner = self.gpu_runner()?;
        let waiting = Instant::now();
        let hold = {
            let _wait = tracing::info_span!("gpu.memory.wait").entered();
            device::DeviceHold::take_memory_until(self.gpu_lock.as_deref(), &self.cancel, until)?
        };
        self.gpu_clock.device(waiting.elapsed(), Duration::ZERO);
        let Some(hold) = hold else { return Ok(None) };
        let held = Arc::new(MemoryHeld {
            runner,
            _memory: hold,
            _span: tracing::info_span!("gpu.memory", kind = self.kind.as_str()),
        });
        *memory = Arc::downgrade(&held);
        Ok(Some(held))
    }
}

/// What a task used that its environment measured (plans/fv/platform.md §3.10 rule 7).
#[derive(Debug, Default)]
struct Measured {
    /// The GPU time and the pass-time part of it, in milliseconds (`None`: no GPU runner).
    gpu: Option<(u64, u64)>,
    read_bytes: u64,
    written_bytes: u64,
    /// Devices opened and pipelines compiled, in milliseconds.
    startup_ms: Option<u64>,
    /// The time the task waited for the device and held it, in milliseconds.
    device: (u64, u64),
}

/// The outcome of a task that panicked: a task error with the panic's message. The task's pool,
/// leases and buffers went with the unwinding; the warm GPU runner of a GPU attempt goes too, so
/// the next one starts on a device that no half-done pass left behind.
fn panicked(message: &TaskMessage, payload: &(dyn std::any::Any + Send)) -> Outcome {
    if message.profile != parallaxcraft_jobs::CPU_PROFILE {
        *WARM_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
    parallaxcraft_pipeline::stages::forget_kept();
    let text = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("a panic with no message");
    Outcome::Failure {
        class: "error".into(),
        code: "panic".into(),
        detail: format!("the task {} panicked: {text}", message.kind),
    }
}

/// Runs one task message to its outcome, with what it used. A panic in the task is its outcome:
/// every attempt gets an end, in a thread and in a runner (pxc-fp4j).
fn run_task(message: &TaskMessage, cancel: Arc<AtomicBool>) -> (Outcome, Measured) {
    let _attempt = tracing::info_span!(
        "attempt",
        attempt = message.attempt.as_str(),
        kind = message.kind.as_str(),
        profile = message.profile.as_str(),
        threads = message.threads
    )
    .entered();
    let clock = Arc::new(GpuClock::default());
    let mut bytes = (0, 0);
    let run = std::panic::AssertUnwindSafe(|| run_task_with(message, cancel, &clock, &mut bytes));
    let outcome = std::panic::catch_unwind(run).unwrap_or_else(|p| panicked(message, p.as_ref()));
    let measured = Measured {
        gpu: clock.millis(),
        read_bytes: bytes.0,
        written_bytes: bytes.1,
        startup_ms: clock.startup_ms(),
        device: clock.device_millis(),
    };
    (outcome, measured)
}

fn run_task_with(
    message: &TaskMessage,
    cancel: Arc<AtomicBool>,
    gpu_clock: &Arc<GpuClock>,
    bytes: &mut (u64, u64),
) -> Outcome {
    let failure = |class: &str, code: &str, detail: String| Outcome::Failure {
        class: class.into(),
        code: code.into(),
        detail,
    };
    let Some(kind) = parallaxcraft_pipeline::stages::task_kind(&message.kind) else {
        return failure(
            "unknown_kind",
            "unknown_kind",
            format!("this build has no task kind {}", message.kind),
        );
    };
    if kind.info().version != message.kind_version {
        return failure(
            "unknown_kind",
            "unknown_kind",
            format!("{} version {}", message.kind, message.kind_version),
        );
    }
    // The host made the store's folders durable when it opened the project: a task flushes only
    // a folder that it makes (pxc-q6v8).
    let store = Dir::open_ambient_dir(&message.store, ambient_authority())
        .map_err(|e| e.to_string())
        .and_then(|d| LocalFolder::open_worker(d).map_err(|e| e.to_string()));
    let store = match store {
        Ok(s) => s,
        Err(e) => return failure("storage", "storage", format!("the store {}: {e}", message.store)),
    };
    let scope = match TempScope::new(&message.node, &message.attempt) {
        Ok(s) => s,
        Err(e) => return failure("error", "bad_task", e.to_string()),
    };
    let mut inputs = Vec::new();
    for i in &message.inputs {
        match i.parse::<ContentHash>() {
            Ok(h) => inputs.push(h),
            Err(e) => return failure("error", "bad_task", e.to_string()),
        }
    }
    let input = TaskInput {
        kind: message.kind.clone(),
        kind_version: message.kind_version,
        items: message.items.clone(),
        item_specs: message.item_specs.clone(),
        inputs,
        params: message.params.clone(),
        segment: message.segment,
        profile: message.profile.clone(),
        variant: message.variant,
    };
    let batch = !message.item_specs.is_empty();
    let on_gpu = input.on_gpu();
    let scratch = message.scratch.as_ref().and_then(scratch_cache);
    let env = Env {
        store: usage::Counted::new(store),
        scope,
        cancel,
        confine: message.confine.clone(),
        confine_write: message.confine_write.clone(),
        gpu: message.gpu.clone(),
        scratch,
        stats: Mutex::default(),
        gpu_clock: Arc::clone(gpu_clock),
        gpu_lock: (!message.gpu_lock.is_empty()).then(|| PathBuf::from(&message.gpu_lock)),
        held: Mutex::new(Weak::new()),
        memory: Mutex::new(Weak::new()),
        lease_memory: kind.gpu_memory_under_lease(),
        kind: message.kind.clone(),
        shares_device: kind.shares_device()
            && parallaxcraft_pipeline::controls::DepthControls::from_env().tasks_per_gpu == 2,
    };
    // The task runs in a pool of its CPU slots: every parallel loop inside it, nested ones
    // too, stays inside its reservation (plans/fv/platform.md §3.10 rule 4).
    let pool = match task_pool(message.threads) {
        Ok(p) => p,
        Err(e) => return failure("resource", "threads", format!("the thread pool of the task: {e}")),
    };
    parallaxcraft_pipeline::stages::before_attempt(&message.kind);
    // What the dropped keeps held on the device leaves the pool too.
    trim_warm_gpu();
    let result = pool.install(|| kind.run(&input, &env)).and_then(|output| {
        // A segment's output state carries its chain status: read back, checked, and reported
        // with the output; a state that cannot be read is no result.
        let chain = match message.segment {
            Some(_) => Some(
                parallaxcraft_pipeline::stage::read_segment(env.store(), &output)
                    .map_err(|e| match e {
                        TaskFailure::Error { detail, .. } => TaskFailure::Error {
                            code: parallaxcraft_jobs::INVALID_RESULT.into(),
                            detail: format!("the segment output is not a segment state: {detail}"),
                        },
                        other => other,
                    })?
                    .status,
            ),
            None => None,
        };
        // A batch with item specs gives its item manifest: read back, its results reported with
        // the output (the job state checks them against the batch's items); a manifest that
        // cannot be read is no result.
        let items = if batch {
            parallaxcraft_pipeline::stage::read_items(env.store(), &output)
                .map_err(|e| match e {
                    TaskFailure::Error { detail, .. } => TaskFailure::Error {
                        code: parallaxcraft_jobs::INVALID_RESULT.into(),
                        detail: format!("the batch output is not an item manifest: {detail}"),
                    },
                    other => other,
                })?
                .items
        } else {
            Vec::new()
        };
        Ok((output, chain, items))
    });
    if on_gpu {
        after_gpu_attempt();
    }
    *bytes = env.store.bytes();
    match result {
        Ok((output, chain, items)) => {
            let stats = env.stats.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
            Outcome::Output { output: output.to_hex(), chain, stats, items }
        }
        Err(e) => {
            let class = match &e {
                TaskFailure::Error { .. } => "error",
                TaskFailure::Resource(_) => "resource",
                TaskFailure::SourceChanged(_) => "source_changed",
                TaskFailure::SourceUnreadable(_) => "source_unreadable",
                TaskFailure::Storage(_) => "storage",
                TaskFailure::DamagedOutput { .. } => "damaged_output",
                TaskFailure::Unrepresentable(_) => "unrepresentable",
                TaskFailure::Cancelled => "cancelled",
                TaskFailure::DeviceLost(_) => "device_lost",
                TaskFailure::DeviceUnavailable(_) => "device_unavailable",
            };
            match e {
                TaskFailure::Error { code, detail } => failure(class, &code, detail),
                // The code carries the damaged name.
                TaskFailure::DamagedOutput { name, detail } => failure(class, &name.to_hex(), detail),
                // The resource's own text (the GPU's out of memory or limit), for the report.
                TaskFailure::Resource(detail) => failure(class, class, detail),
                other => failure(class, class, other.to_string()),
            }
        }
    }
}

/// The thread pool of a task with `threads` CPU slots. Its threads end when the task's pool is
/// dropped.
fn task_pool(threads: u32) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(usize::try_from(threads.max(1)).unwrap_or(1))
        .thread_name(|i| format!("task-{i}"))
        .build()
}

/// The attempt end of a runner outcome.
pub fn attempt_end(outcome: Outcome) -> AttemptEnd {
    match outcome {
        Outcome::Output { output, chain, stats, items } => match output.parse() {
            Ok(output) => AttemptEnd::Committed { output, chain, stats, items },
            Err(_) => {
                AttemptEnd::Error { code: "bad_output".into(), detail: format!("not a name: {output}") }
            }
        },
        Outcome::Failure { class, code, detail } => match class.as_str() {
            "resource" => AttemptEnd::Resource { class: ResourceClass::TaskSized, detail, used: None },
            // The same variant again, on a device opened anew (plans/fv/jobs.md §4.3).
            // The runner could not open the device: the same, in a new runner process.
            "device_lost" | "device_unavailable" => {
                AttemptEnd::Resource { class: ResourceClass::NodeSide, detail, used: None }
            }
            "source_changed" => {
                AttemptEnd::Blocked { reason: BlockReason::SourceChanged, detail, damaged: None }
            }
            "source_unreadable" => {
                AttemptEnd::Blocked { reason: BlockReason::SourceUnreadable, detail, damaged: None }
            }
            "storage" => AttemptEnd::Blocked { reason: BlockReason::Storage, detail, damaged: None },
            "damaged_output" => {
                AttemptEnd::Blocked { reason: BlockReason::Storage, detail, damaged: code.parse().ok() }
            }
            "unrepresentable" => AttemptEnd::Unrepresentable { reason: detail },
            "cancelled" => AttemptEnd::Released,
            _ => AttemptEnd::Error { code, detail },
        },
    }
}

fn message_of(
    a: &Assignment,
    node: &str,
    store: &str,
    (confine, confine_write): (&[KeptRoot], Option<&[KeptRoot]>),
    gpu: &str,
    gpu_lock: Option<&std::path::Path>,
    scratch: Option<&Scratch>,
) -> TaskMessage {
    let profile = a.spec.profile_of(a.variant).to_string();
    // Only a GPU attempt needs the device, and its lock.
    let on_gpu = profile != parallaxcraft_jobs::CPU_PROFILE;
    let gpu = if on_gpu { gpu.to_string() } else { String::new() };
    let gpu_lock = match gpu_lock {
        Some(path) if on_gpu => path.display().to_string(),
        _ => String::new(),
    };
    TaskMessage {
        scratch: scratch.cloned(),
        confine: confine.to_vec(),
        confine_write: confine_write.map(<[KeptRoot]>::to_vec),
        attempt: a.name(),
        node: node.to_string(),
        store: store.to_string(),
        kind: a.spec.kind.clone(),
        kind_version: a.spec.kind_version,
        items: a.spec.items.clone(),
        item_specs: a.spec.item_specs.clone(),
        inputs: a.inputs.iter().map(ContentHash::to_hex).collect(),
        params: a.spec.params.clone(),
        segment: a.spec.segment.as_ref().map(|s| s.index),
        threads: a.resources.cpu.max(1),
        profile,
        variant: a.spec.profile_index(a.variant),
        gpu,
        gpu_lock,
    }
}

/// One runner process.
#[derive(Debug)]
struct Runner {
    /// A stable id in this worker (the reader thread names its runner by it).
    id: u64,
    child: Child,
    /// Its input; `None` once it is retired: it ends at the end of its input and gets no attempt.
    input: Option<ChildStdin>,
    /// The thread that reads its output; it ends when the runner's output closes.
    reader: Option<JoinHandle<()>>,
    /// The attempt it runs.
    busy: Option<(JobId, AttemptId)>,
    /// It ran a GPU attempt, so it keeps a device open: GPU attempts go to it first, CPU
    /// attempts to the others first, so one process holds the device.
    gpu: bool,
    /// The device it keeps open (the `gpu` setting text of its last GPU attempt): a GPU attempt
    /// on that device goes to it before a runner that keeps another (plans/fv/jobs.md §4.7 "GPU
    /// slots": a runner keeps its device).
    device: Option<String>,
    /// Its identity, read once at its start, which this worker vouches for while it holds the
    /// runner (its admissions ask the system nothing about it).
    vouch: Vouch,
    /// The memory of its attempt ([`memory`]).
    watch: memory::Watch,
    /// Its resident memory at its handshake: what a fresh runner holds. What it holds beyond it
    /// when idle is kept from its attempts ([`memory::KEPT_ALLOWANCE`]).
    floor: u64,
    /// The device bytes it said it keeps after its last attempt (a kind's kept device index,
    /// plans/fv/platform.md §3.6 "Warm runners"), set by its reader thread.
    kept_gpu: Arc<AtomicU64>,
}

/// The memory of one of this worker's runners now (pxc-dncb).
#[derive(Clone, Copy, Debug)]
struct RunnerMemory {
    id: u64,
    pid: u32,
    /// What it holds now, and what of it a fresh runner's floor and its attempt's reservation
    /// cover (a retired runner: all of it, it ends).
    holding: Holding,
    /// It can take an attempt: what it holds beyond its floor is kept from its attempts.
    idle: bool,
}

impl RunnerMemory {
    /// What it keeps from its attempts while idle, beyond [`memory::KEPT_ALLOWANCE`] (which a
    /// fresh runner may come to hold as well, and is ours): reclaimable, used until freed.
    fn kept(&self) -> u64 {
        if self.idle { self.holding.beyond().saturating_sub(memory::KEPT_ALLOWANCE) } else { 0 }
    }
}

/// What of the memory of `runners` is covered, with no look at their memory yet (`resident` 0).
fn runner_cover(runners: &[Runner]) -> Vec<RunnerMemory> {
    runners
        .iter()
        .map(|r| {
            let covered = match (r.busy, &r.input) {
                (Some(_), _) => r.floor.saturating_add(r.watch.reserved),
                (None, Some(_)) => r.floor,
                // Retired: it ends, and all its memory with it.
                (None, None) => u64::MAX,
            };
            RunnerMemory {
                id: r.id,
                pid: r.child.id(),
                holding: Holding { resident: 0, covered },
                idle: r.idle(),
            }
        })
        .collect()
}

/// The memory of `runners` now, in one query.
fn runner_memory(runners: &[Runner]) -> Vec<RunnerMemory> {
    let mut list = runner_cover(runners);
    let pids: Vec<u32> = list.iter().map(|m| m.pid).collect();
    for (m, resident) in list.iter_mut().zip(memory::resident_each(&pids)) {
        m.holding.resident = resident.unwrap_or(0);
    }
    list
}

/// The idle runners to retire so that `need` fits ([`Worker::reclaim_kept`]): of `keeping`, each
/// `(chosen for an attempt of this pass, memory kept, id)`, those not chosen first, the one that
/// keeps the most first, until `need` fits `room` (the room with that much kept memory freed).
/// None while it fits.
fn to_retire(mut keeping: Vec<(bool, u64, u64)>, need: u64, room: impl Fn(u64) -> u64) -> Vec<u64> {
    keeping.sort_unstable_by_key(|&(chosen, kept, _)| (chosen, std::cmp::Reverse(kept)));
    let mut freed = 0u64;
    let mut retired = Vec::new();
    for (_, kept, id) in keeping {
        if need <= room(freed) {
            break;
        }
        freed = freed.saturating_add(kept);
        retired.push(id);
    }
    retired
}

/// The system memory that attempts ask for together on a node with the budget `full`, as admission
/// counts it: on unified memory with their GPU memory ([`Resources::memory_from`]).
fn memory_asked<'a>(asked: impl Iterator<Item = &'a Resources>, full: &Resources) -> u64 {
    asked.map(|r| r.memory_from(full)).fold(0, u64::saturating_add)
}

/// The idle runners to retire for the device memory they keep ([`Worker::reclaim_kept_gpu`]): of
/// `keeping`, each `(false, device bytes kept, id)`, the one that keeps the most first, until
/// `asked` (the GPU attempts of a pass, summed) fits `free` (the budget less the reservations)
/// beside what the others still keep. None while it fits.
fn kept_gpu_to_retire(keeping: Vec<(bool, u64, u64)>, asked: &Resources, free: &Resources) -> Vec<u64> {
    let need = asked.gpu_memory_from(free);
    let kept = keeping.iter().map(|&(_, k, _)| k).fold(0u64, u64::saturating_add);
    to_retire(keeping, need, |freed| free.gpu_memory.saturating_sub(kept.saturating_sub(freed)))
}

/// The machine's memory as admission sees it ([`Worker::live_budget`]).
#[derive(Clone, Copy, Debug)]
struct MemoryNow {
    machine: MachineMemory,
    /// What of the used memory our reservations and runners' floors cover.
    ours: u64,
    /// What idle runners keep beyond their floors: reclaimable.
    kept: u64,
    /// The resident memory of this process (the coordinator, the GUI) where no reservation
    /// covers it ([`LiveMemory::of`]).
    own: u64,
}

impl Runner {
    /// Ends the runner: closes its input (a runner ends at the end of its input), waits for
    /// the process, then for its reader thread. Gives how the process ended.
    fn end(self) -> Option<std::process::ExitStatus> {
        let Runner { mut child, input, reader, .. } = self;
        drop(input);
        let status = child.wait().ok();
        if let Some(reader) = reader {
            let _ = reader.join();
        }
        status
    }

    /// Whether it can take an attempt: idle and not retired.
    fn idle(&self) -> bool {
        self.busy.is_none() && self.input.is_some()
    }
}

#[derive(Debug)]
enum Mode {
    Threads {
        cancels: Mutex<BTreeMap<(JobId, AttemptId), Arc<AtomicBool>>>,
        /// The task threads; finished ones are joined in `wait`, the rest on drop.
        tasks: Mutex<Vec<JoinHandle<()>>>,
    },
    Processes {
        command: RunnerCommand,
        runners: Mutex<Vec<Runner>>,
    },
}

/// Joins the threads of `handles` that have finished.
fn join_finished(handles: &mut Vec<JoinHandle<()>>) {
    let (done, running): (Vec<_>, Vec<_>) = handles.drain(..).partition(JoinHandle::is_finished);
    for h in done {
        let _ = h.join();
    }
    *handles = running;
}

/// The worker.
#[derive(Debug)]
pub struct Worker {
    node: String,
    store: String,
    slots: usize,
    mode: Mode,
    admission: Admission,
    workstation: Option<Workstation>,
    /// The reservations of this worker, by key (mirrored in the workstation record).
    reserved: Mutex<BTreeMap<String, (Resources, Option<String>)>>,
    running: Mutex<usize>,
    next_runner: std::sync::atomic::AtomicU64,
    /// Ends, with the id of the runner that sent them (`None`: a thread or the worker).
    sender: Sender<(Option<u64>, Finished)>,
    receiver: Mutex<Receiver<(Option<u64>, Finished)>>,
    /// The kept read roots of the job that it runs ([`confine`]); empty: the user's rights.
    confine: Vec<KeptRoot>,
    /// The kept write roots of the job that it runs; `None`: the user's rights.
    confine_write: Option<Vec<KeptRoot>>,
    /// The run's `gpu` setting: the device of its GPU attempts.
    gpu: GpuSetting,
    /// The scratch cache that its tasks use (none: they compute everything).
    scratch: Option<Scratch>,
    /// When it last looked at the memory of its runners ([`memory`]).
    watched: Mutex<Instant>,
    /// Where it reads the machine's memory now ([`MachineWatch`]).
    machine: MachineWatch,
    /// Why its tasks get less memory than the budget now, when they do ([`LiveMemory::note`]).
    lowered: Mutex<Option<String>>,
}

/// Where a worker reads the memory of the machine now, for the budget of its admission
/// (pxc-divi; [`LiveMemory`]): while a job runs, memory that other programs take is taken from
/// what new tasks may reserve, and new tasks wait until it is back (the coordinator shows the
/// wait with [`LiveMemory::note`]); running tasks are never ended for it.
#[derive(Clone, Debug, Default)]
pub enum MachineWatch {
    /// What the system shows ([`MachineMemory::now`]).
    #[default]
    System,
    /// A machine given by hand (tests): its available memory changes as another program's use.
    Given(Arc<Mutex<MachineMemory>>),
}

impl MachineWatch {
    fn now(&self) -> Option<MachineMemory> {
        match self {
            Self::System => MachineMemory::now(),
            Self::Given(m) => Some(*m.lock().unwrap_or_else(PoisonError::into_inner)),
        }
    }
}

/// The `Finished` that a reader thread sends when its runner process stopped.
const RUNNER_STOPPED: AttemptId = AttemptId(0);

/// The worker of runner processes that a client keeps between its jobs (plans/fv/platform.md
/// §3.6 "Warm runners": a runner lives across tasks and across jobs). Clones share it. A job
/// takes the kept worker when it fits (the same node, slots and runner command), sets its own
/// project, budget, GPU setting, scratch and confinement on it, and gives it back when it ends
/// with nothing in flight. A job that finds it taken (another job of the client runs) makes a
/// worker of its own, as before; only one is kept.
#[derive(Clone, Debug, Default)]
pub struct RunnerPool(Arc<Mutex<Option<Worker>>>);

impl RunnerPool {
    /// The kept worker of `node` with `slots` and `command`, with its runners that still live;
    /// else a new worker of runner processes.
    pub fn take(&self, node: &str, store: &str, slots: usize, command: &RunnerCommand) -> Worker {
        let kept = self.0.lock().ok().and_then(|mut k| k.take());
        match kept {
            Some(mut w) if w.node == node && w.slots == slots.max(1) && w.command() == Some(command) => {
                w.store = store.into();
                w.reap_stopped();
                w
            }
            _ => Worker::processes(node, store, slots, command.clone()),
        }
    }

    /// Keeps `worker` for the next job when no attempt of it runs and no other worker is kept;
    /// else it is dropped (its runners end).
    pub fn keep(&self, worker: Worker) {
        if worker.running.lock().map(|r| *r != 0).unwrap_or(true) || worker.command().is_none() {
            return;
        }
        if let Ok(mut kept) = self.0.lock()
            && kept.is_none()
        {
            *kept = Some(worker);
        }
    }

    /// Ends the kept runners (the app frees their memory, or closes).
    pub fn clear(&self) {
        let kept = self.0.lock().ok().and_then(|mut k| k.take());
        drop(kept);
    }

    /// The process ids of the kept runners, not those retired (tests and `doctor`).
    pub fn runner_ids(&self) -> Vec<u32> {
        self.ids(|_| true)
    }

    /// The process ids of the kept runners that hold a GPU device (tests).
    pub fn device_runner_ids(&self) -> Vec<u32> {
        self.ids(|r| r.gpu)
    }

    fn ids(&self, chosen: impl Fn(&Runner) -> bool) -> Vec<u32> {
        let kept = self.0.lock();
        let Some(Mode::Processes { runners, .. }) =
            kept.as_ref().ok().and_then(|k| k.as_ref()).map(|w| &w.mode)
        else {
            return Vec::new();
        };
        runners
            .lock()
            .map(|r| r.iter().filter(|r| r.input.is_some() && chosen(r)).map(|r| r.child.id()).collect())
            .unwrap_or_default()
    }
}

impl Worker {
    fn new(node: &str, store: &str, slots: usize, mode: Mode) -> Self {
        let (sender, receiver) = channel();
        Self {
            node: node.into(),
            store: store.into(),
            slots: slots.max(1),
            mode,
            admission: Admission::defaults(slots),
            workstation: None,
            reserved: Mutex::new(BTreeMap::new()),
            running: Mutex::new(0),
            next_runner: std::sync::atomic::AtomicU64::new(1),
            sender,
            receiver: Mutex::new(receiver),
            confine: Vec::new(),
            confine_write: None,
            gpu: GpuSetting::Off,
            scratch: None,
            watched: Mutex::new(Instant::now()),
            machine: MachineWatch::System,
            lowered: Mutex::new(None),
        }
    }

    /// Reads the machine's memory from `machine` (the default: the system).
    pub fn with_machine(mut self, machine: MachineWatch) -> Self {
        self.machine = machine;
        self
    }

    /// The budget of admission now: the full budget, its memory lowered to what the machine
    /// holds beside other programs ([`LiveMemory`]). `holders`: the processes that hold the live
    /// reservations and the memory these reserve, whose memory is ours as far as the reservations
    /// cover it ([`Holding`], pxc-dncb), as is this worker's runners' memory as far as a fresh
    /// runner's floor and the reservation of its attempt cover it and, for tasks in threads, this
    /// process. What a runner keeps beyond, idle, is reclaimable (plans/fv/jobs.md §4.7: it never
    /// by itself keeps a task from starting): `strict` counts it as used (the worker frees it in
    /// [`Self::reclaim_kept`] before it admits), else as ours (what the coordinator grants by).
    /// Remembers why it is lowered (not `strict`).
    fn live_budget(&self, holders: &[(u32, u64)], strict: bool) -> Resources {
        let full = self.admission.budget;
        let Some(now) = self.memory_now(holders, None) else { return full };
        let live = LiveMemory::of(
            now.machine,
            if strict { now.ours } else { now.ours.saturating_add(now.kept) },
            now.own,
        );
        if strict {
            return live.limit(&full);
        }
        let note = live.note(&full);
        if let Ok(mut lowered) = self.lowered.lock()
            && *lowered != note
        {
            match &note {
                Some(n) if lowered.is_none() => eprintln!("worker: {n}"),
                None if lowered.is_some() => {
                    eprintln!("worker: the tasks may use their whole memory budget again")
                }
                _ => {}
            }
            *lowered = note;
        }
        live.limit(&full)
    }

    /// The machine's memory now as admission sees it ([`Self::live_budget`]); `runners`: this
    /// worker's runners, when the caller holds their table (else they are read if the table is
    /// free). `None` when the system does not show its memory.
    fn memory_now(&self, holders: &[(u32, u64)], runners: Option<&[RunnerMemory]>) -> Option<MemoryNow> {
        let machine = self.machine.now()?;
        // This worker's runners, their memory read below with the holders' when not given.
        let (mut own, given) = match (runners, &self.mode) {
            (Some(r), _) => (r.to_vec(), true),
            // Not waited for: the caller may hold the table.
            (None, Mode::Processes { runners, .. }) => {
                (runners.try_lock().map(|r| runner_cover(&r)).unwrap_or_default(), false)
            }
            (None, Mode::Threads { .. }) => (Vec::new(), true),
        };
        let mut covered: BTreeMap<u32, u64> = BTreeMap::new();
        for &(pid, memory) in holders {
            let c = covered.entry(pid).or_default();
            *c = c.saturating_add(memory);
        }
        // Tasks in threads: this process is theirs, all of it.
        if matches!(self.mode, Mode::Threads { .. }) {
            covered.insert(std::process::id(), u64::MAX);
        }
        for r in &own {
            covered.remove(&r.pid);
        }
        // One query of the system for all (pxc-mdif), this process last where no reservation
        // covers it.
        let me = std::process::id();
        let mut pids: Vec<u32> = covered.keys().copied().collect();
        if !given {
            pids.extend(own.iter().map(|m| m.pid));
        }
        let measure_me = !covered.contains_key(&me);
        if measure_me {
            pids.push(me);
        }
        let residents = memory::resident_each(&pids);
        let (held, rest) = residents.split_at(covered.len());
        let (mine, me_now) = rest.split_at(rest.len() - usize::from(measure_me));
        for (m, resident) in own.iter_mut().zip(mine) {
            m.holding.resident = resident.unwrap_or(0);
        }
        let this_process = me_now.first().copied().flatten().unwrap_or(0);
        let mut ours = covered
            .values()
            .zip(held)
            .map(|(&covered, resident)| Holding { resident: resident.unwrap_or(0), covered }.ours())
            .fold(0u64, u64::saturating_add);
        let mut kept = 0u64;
        for r in &own {
            // A busy runner's memory beyond its cover is used; an idle one's is kept, but for the
            // allowance a fresh runner may come to hold.
            let beyond = if r.idle { r.kept() } else { r.holding.beyond() };
            ours = ours.saturating_add(r.holding.resident.saturating_sub(beyond));
            kept = kept.saturating_add(r.kept());
        }
        Some(MemoryNow { machine, ours, kept, own: this_process })
    }

    /// The reservations of the workstation now with their holders and memory (no record, or one
    /// that cannot be read now: this worker's; `start` checks again).
    fn reservations_now(&self) -> (Resources, Vec<(u32, u64)>) {
        match self.workstation.as_ref().map(Workstation::reservations) {
            Some(Ok(list)) => (
                list.iter().fold(Resources::default(), |sum, r| sum.plus(&r.resources)),
                list.iter().map(|r| (r.holder.pid, r.resources.memory)).collect(),
            ),
            None | Some(Err(_)) => (self.reserved_here(), Vec::new()),
        }
    }

    /// Frees the memory that idle runners keep from their attempts when the attempts of this pass
    /// do not fit beside it (plans/fv/jobs.md §4.7, plans/fv/platform.md §3.6 "Warm runners": an
    /// idle runner stops when a task needs its memory; pxc-dncb): the idle runners not chosen
    /// that keep the most are retired first, then a chosen runner that keeps memory (the warm
    /// device runner: its attempt goes to a fresh runner, which compiles its pipelines again)
    /// until they fit. Nothing is freed while they fit: a warm runner stays warm.
    /// `fresh`: the memory of the attempts that go to new runners, with their GPU memory on unified
    /// memory, as admission counts it ([`Resources::memory_from`]; without it the kept memory stayed,
    /// admission refused the attempt, and the coordinator granted it again at once, pxc-g952s). Gives the attempts whose
    /// runner was retired: they go to new runners.
    fn reclaim_kept(
        &self,
        runners: &mut [Runner],
        looked: &[RunnerMemory],
        ready: &mut Vec<(Assignment, ProcessIdentity, u64)>,
        fresh: u64,
    ) -> Vec<Assignment> {
        // The runners as they are now (some ended or retired since `looked`), their memory as looked.
        let mut snapshot = runner_cover(runners);
        for m in &mut snapshot {
            m.holding.resident = looked.iter().find(|l| l.id == m.id).map_or(0, |l| l.holding.resident);
        }
        let keeping: Vec<(bool, u64, u64)> = snapshot
            .iter()
            .filter(|m| m.kept() > 0)
            .map(|m| (ready.iter().any(|(_, _, id)| *id == m.id), m.kept(), m.id))
            .collect();
        if keeping.is_empty() {
            return Vec::new();
        }
        let (used, holders) = self.reservations_now();
        let Some(now) = self.memory_now(&holders, Some(&snapshot)) else { return Vec::new() };
        let full = self.admission.budget;
        let room = |freed: u64| {
            LiveMemory::of(now.machine, now.ours.saturating_add(freed), now.own)
                .limit(&full)
                .minus(&used)
                .memory
        };
        let need = memory_asked(ready.iter().map(|(a, ..)| &a.resources), &full).saturating_add(fresh);
        let mut moved = Vec::new();
        for id in to_retire(keeping, need, room) {
            let Some(r) = runners.iter_mut().find(|r| r.id == id) else { continue };
            eprintln!(
                "worker: an idle runner keeps memory from its attempts that the next attempts need: it is retired"
            );
            r.input = None;
            if let Some(at) = ready.iter().position(|(_, _, r)| *r == id) {
                moved.push(ready.remove(at).0);
            }
        }
        moved
    }

    /// Retires the idle runners that keep device memory from their attempts (a kind's kept
    /// device index) when the GPU attempts of this pass do not fit beside the reservations and
    /// that kept memory (plans/fv/platform.md §3.6 "Warm runners": kept device memory counts
    /// against the budget also when the runner is idle, and the runner stops when a task needs
    /// it): those that keep the most first, until they fit. The runners chosen for this pass are
    /// not counted: what they keep is their attempt's (its reservation covers it) or is dropped
    /// when it starts. Nothing is freed while they fit.
    fn reclaim_kept_gpu(
        &self,
        runners: &mut [Runner],
        ready: &[(Assignment, ProcessIdentity, u64)],
        fresh: &[Assignment],
    ) {
        let keeping: Vec<(bool, u64, u64)> = runners
            .iter()
            .filter(|r| r.idle() && !ready.iter().any(|(_, _, id)| *id == r.id))
            .map(|r| (false, r.kept_gpu.load(Ordering::Relaxed), r.id))
            .filter(|&(_, kept, _)| kept > 0)
            .collect();
        let asked = ready
            .iter()
            .map(|(a, ..)| &a.resources)
            .chain(fresh.iter().map(|a| &a.resources))
            .filter(|r| r.gpu_memory_held() > 0)
            .fold(Resources::default(), |sum, r| sum.plus(r));
        if keeping.is_empty() || asked.gpu_memory_held() == 0 {
            return;
        }
        let (used, _) = self.reservations_now();
        for id in kept_gpu_to_retire(keeping, &asked, &self.admission.budget.minus(&used)) {
            if let Some(r) = runners.iter_mut().find(|r| r.id == id) {
                eprintln!(
                    "worker: an idle runner keeps device memory from its attempts that the next attempts need: it is retired"
                );
                r.input = None;
            }
        }
    }

    /// Gives its tasks this scratch cache ([`scratch_setting`]).
    pub fn with_scratch(mut self, scratch: Option<Scratch>) -> Self {
        self.scratch = scratch;
        self
    }

    /// Confines the source reads of its tasks to these kept read roots of the job, and the
    /// export writes to its kept write roots (`None`: the user's rights).
    pub fn with_confinement(mut self, roots: Vec<KeptRoot>, write: Option<Vec<KeptRoot>>) -> Self {
        self.confine = roots;
        self.confine_write = write;
        self
    }

    /// The device an attempt opens and the name of its lease's lock file, which is next to the
    /// workstation record (one per device of the workstation): the GPU slot of its grant's
    /// device (plans/fv/jobs.md §4.7 "GPU slots"), else the run's setting and the one lock.
    fn gpu_of(&self, a: &Assignment) -> (String, String) {
        match a.device.as_deref().and_then(|d| self.admission.gpu_slot(d)) {
            Some(slot) => (slot.setting.clone(), slot.lock_file()),
            None => (self.gpu.as_text().into_owned(), device::LOCK_FILE.to_string()),
        }
    }

    /// The run's `gpu` setting: its GPU attempts open this device. The GPU budget of the node
    /// is [`Admission::with_gpu`].
    pub fn with_gpu(mut self, setting: GpuSetting) -> Self {
        self.gpu = setting;
        self
    }

    /// A worker that runs tasks in runner processes.
    pub fn processes(node: &str, store: &str, slots: usize, command: RunnerCommand) -> Self {
        Self::new(node, store, slots, Mode::Processes { command, runners: Mutex::new(Vec::new()) })
    }

    /// The command of its runner processes; `None`: it runs tasks in threads.
    fn command(&self) -> Option<&RunnerCommand> {
        match &self.mode {
            Mode::Processes { command, .. } => Some(command),
            Mode::Threads { .. } => None,
        }
    }

    /// Drops the idle runners whose process has ended since the last job (a runner killed
    /// while kept), and the retired ones: the next attempt starts a new one instead of meeting a
    /// closed pipe.
    fn reap_stopped(&mut self) {
        let Mode::Processes { runners, .. } = &mut self.mode else { return };
        let Ok(runners) = runners.get_mut() else { return };
        let mut live = Vec::with_capacity(runners.len());
        for mut r in runners.drain(..) {
            if r.busy.is_none() && (r.input.is_none() || !matches!(r.child.try_wait(), Ok(None))) {
                r.end();
            } else {
                live.push(r);
            }
        }
        *runners = live;
    }

    /// Ends idle runners when the system has less memory available than `need` (an attempt's
    /// reservation): the user's programs or a task need it more than a warm runner (platform
    /// §3.6). Runners that hold no device go first; those of `keep` (the runners chosen for the
    /// attempts of this start) stay.
    fn free_idle_runners(runners: &mut Vec<Runner>, keep: &[u64], need: u64) {
        let enough = || need == 0 || admission::available_memory().is_none_or(|free| free >= need);
        if enough() {
            return;
        }
        let mut idle: Vec<(bool, u64)> = runners
            .iter()
            .filter(|r| r.busy.is_none() && !keep.contains(&r.id))
            .map(|r| (r.gpu, r.id))
            .collect();
        idle.sort_unstable();
        for (_, id) in idle {
            if enough() {
                break;
            }
            if let Some(at) = runners.iter().position(|r| r.id == id) {
                runners.remove(at).end();
            }
        }
    }

    /// A worker that runs tasks in threads (tests only).
    pub fn threads(node: &str, store: &str, slots: usize) -> Self {
        Self::new(
            node,
            store,
            slots,
            Mode::Threads { cancels: Mutex::new(BTreeMap::new()), tasks: Mutex::new(Vec::new()) },
        )
    }

    /// Sets the budget and the workstation record (the default: the budget of
    /// [`Admission::defaults`] with no record).
    pub fn with_admission(mut self, admission: Admission) -> Self {
        self.workstation = admission.record.as_deref().map(Workstation::new);
        self.admission = admission;
        self
    }

    /// The key of an attempt's reservation, unique on the workstation.
    fn key(&self, job: JobId, attempt: AttemptId) -> String {
        format!("{}#j{job}-a{attempt}", self.store)
    }

    /// The reservations of this worker together.
    fn reserved_here(&self) -> Resources {
        let reserved =
            self.reserved.lock().map(|r| r.values().map(|(r, _)| *r).collect::<Vec<_>>()).unwrap_or_default();
        reserved.iter().fold(Resources::default(), |sum, r| sum.plus(r))
    }

    /// Admission of attempts, each with the identity of the runner that will run it: the check
    /// of the free resources and the reservations, in one step before any runner gets its task
    /// (under the lock of the workstation record when there is one, durable when it returns). An
    /// attempt that is not admitted has its end here: a grant that does not fit goes back, not
    /// counted; a record that cannot be used is a storage end (the job pauses with it). Gives
    /// the admitted ones.
    fn admit<T>(&self, asked: Vec<(Assignment, ProcessIdentity, T)>) -> Vec<(Assignment, T)> {
        let keys: Vec<String> = asked.iter().map(|(a, ..)| self.key(a.job, a.attempt)).collect();
        let mut reserved = self.reserved.lock().unwrap_or_else(PoisonError::into_inner);
        let shortfalls = match &self.workstation {
            Some(ws) => {
                let list = asked
                    .iter()
                    .zip(&keys)
                    .map(|((a, holder, _), key)| Reservation {
                        key: key.clone(),
                        holder: *holder,
                        resources: a.resources,
                        device: self.device_of(a),
                    })
                    .collect();
                ws.reserve_within(
                    |live| {
                        let holders: Vec<(u32, u64)> =
                            live.iter().map(|r| (r.holder.pid, r.resources.memory)).collect();
                        self.live_budget(&holders, true)
                    },
                    &self.admission.gpus,
                    list,
                )
            }
            None => {
                let budget = self.live_budget(&[], true);
                let mut used = reserved.values().fold(Resources::default(), |sum, (r, _)| sum.plus(r));
                let mut devices = admission::devices_free(
                    &self.admission.gpus,
                    reserved.values().map(|(r, d)| (r, d.as_deref())).collect::<Vec<_>>(),
                );
                Ok(asked
                    .iter()
                    .map(|(a, ..)| {
                        let device = self.device_of(a);
                        let on = devices.iter_mut().find(|(n, _)| Some(n.as_str()) == device.as_deref());
                        let gpu = admission::gpu_side(&a.resources);
                        let short = a.resources.shortfall(&budget.minus(&used)).or_else(|| {
                            on.as_ref()
                                .and_then(|(n, left)| gpu.shortfall(left).map(|s| format!("{s} (on {n})")))
                        });
                        if short.is_none() {
                            used = used.plus(&a.resources);
                            if let Some((_, left)) = on {
                                *left = left.minus(&gpu);
                            }
                        }
                        short
                    })
                    .collect())
            }
        };
        let refusals: Vec<Option<AttemptEnd>> = match shortfalls {
            Ok(list) => list.into_iter().map(|s| s.map(|detail| AttemptEnd::NoFit { detail })).collect(),
            Err(e) => {
                let detail = format!("the workstation record: {e}");
                let end = AttemptEnd::Blocked { reason: BlockReason::Storage, detail, damaged: None };
                vec![Some(end); asked.len()]
            }
        };
        let mut admitted = Vec::with_capacity(asked.len());
        for (((a, _, with), key), refusal) in asked.into_iter().zip(keys).zip(refusals) {
            match refusal {
                Some(end) => self.end_unstarted(&a, end),
                None => {
                    reserved.insert(key, (a.resources, self.device_of(&a)));
                    admitted.push((a, with));
                }
            }
        }
        admitted
    }

    /// The GPU slot of a GPU attempt, when the node has it: the device line of its grant.
    fn device_of(&self, a: &Assignment) -> Option<String> {
        let on_gpu = a.spec.profile_of(a.variant) != parallaxcraft_jobs::CPU_PROFILE;
        a.device
            .as_deref()
            .filter(|_| on_gpu)
            .and_then(|d| self.admission.gpu_slot(d))
            .map(|g| g.name.clone())
    }

    /// The end of an attempt that no runner got.
    fn end_unstarted(&self, a: &Assignment, end: AttemptEnd) {
        let _ = self.sender.send((None, Finished { job: a.job, attempt: a.attempt, end, usage: None }));
    }

    /// An attempt whose runner cannot start or take the task: a node-side end.
    fn fail(&self, a: &Assignment, detail: String) {
        eprintln!("worker: {detail}");
        self.end_unstarted(a, AttemptEnd::Resource { class: ResourceClass::NodeSide, detail, used: None });
    }

    /// Ends the reservation of an attempt, after its end came from its runner.
    fn release(&self, job: JobId, attempt: AttemptId) {
        let key = self.key(job, attempt);
        let held = self.reserved.lock().ok().and_then(|mut r| r.remove(&key)).is_some();
        if let (true, Some(ws)) = (held, &self.workstation)
            && let Err(e) = ws.release(std::slice::from_ref(&key))
        {
            // The record keeps it until a later step shows that this process has ended.
            eprintln!("worker: the reservation {key} stays in the workstation record: {e}");
        }
    }

    /// A runner for each assignment, by its id: an idle one, else a new one. The new runners
    /// start side by side and stay in their bounded start state (the handshake only) until their
    /// reservations are recorded. An assignment whose runner cannot start has its end here.
    fn runners_for(
        &self,
        command: &RunnerCommand,
        table: &Mutex<Vec<Runner>>,
        assignments: Vec<Assignment>,
    ) -> Vec<(Assignment, ProcessIdentity, u64)> {
        let mut chosen: Vec<u64> = Vec::with_capacity(assignments.len());
        let mut ready = Vec::with_capacity(assignments.len());
        let mut without = Vec::new();
        {
            let mut runners = table.lock().unwrap_or_else(PoisonError::into_inner);
            // The memory of the runners, in one query; what each idle runner keeps from its
            // attempts ([`memory::KEPT_ALLOWANCE`]).
            let looked = runner_memory(&runners);
            let kept: BTreeMap<u64, u64> =
                looked.iter().filter(|m| m.idle).map(|m| (m.id, m.holding.beyond())).collect();
            for a in assignments {
                // An idle runner, the one that holds the device first for a GPU attempt (its device
                // is kept on purpose) and last for a CPU attempt; for a CPU attempt only one that
                // keeps little.
                let on_gpu = a.spec.profile_of(a.variant) != parallaxcraft_jobs::CPU_PROFILE;
                let wanted = on_gpu.then(|| self.gpu_of(&a).0);
                let found = runners
                    .iter()
                    .filter(|r| r.idle() && !chosen.contains(&r.id))
                    .filter(|r| {
                        (on_gpu && r.gpu) || kept.get(&r.id).is_none_or(|&k| k <= memory::KEPT_ALLOWANCE)
                    })
                    .min_by_key(|r| (r.gpu != on_gpu, on_gpu && r.device != wanted))
                    .map(|r| (r.id, r.vouch.identity()));
                chosen.extend(found.map(|(id, _)| id));
                // Kept runners give way when the memory is needed (platform §3.6).
                let need = a.resources.memory_from(&self.admission.budget);
                Self::free_idle_runners(&mut runners, &chosen, need);
                match found {
                    Some((id, holder)) => ready.push((a, holder, id)),
                    None => without.push(a),
                }
            }
            // An idle CPU runner that keeps more than a fresh one and got no attempt is retired:
            // its memory is in no reservation, and a fresh runner serves the next attempt. A
            // runner with a device stays warm (platform §3.6 "Warm runners").
            for r in runners.iter_mut().filter(|r| r.idle() && !r.gpu && !chosen.contains(&r.id)) {
                if kept.get(&r.id).is_some_and(|&k| k > memory::KEPT_ALLOWANCE) {
                    r.input = None;
                }
            }
            // As admission counts them: on unified memory with their GPU memory (pxc-g952s).
            let fresh = memory_asked(without.iter().map(|a| &a.resources), &self.admission.budget);
            without.extend(self.reclaim_kept(&mut runners, &looked, &mut ready, fresh));
            self.reclaim_kept_gpu(&mut runners, &ready, &without);
        }
        // The processes are made one after the other: where a pipe is not made close-on-exec in
        // one step (macOS), a process made beside it could inherit the input of another runner,
        // which would then never see its end (plans/fv/platform.md §3.9). What takes the time is
        // the start of each program, to its handshake.
        let spawned: Vec<Result<Spawned, String>> = without.iter().map(|_| spawn_runner(command)).collect();
        let started: Vec<Result<Runner, String>> = std::thread::scope(|s| {
            let greetings: Vec<_> =
                spawned.into_iter().map(|r| s.spawn(|| r.and_then(|r| self.greet_runner(r)))).collect();
            greetings
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("the start of a runner panicked".into())))
                .collect()
        });
        for (a, runner) in without.into_iter().zip(started) {
            match runner {
                Ok(r) => {
                    ready.push((a, r.vouch.identity(), r.id));
                    table.lock().unwrap_or_else(PoisonError::into_inner).push(r);
                }
                Err(e) => self.fail(&a, e),
            }
        }
        ready
    }

    /// The handshake with a runner process just made, and the thread that reads its answers.
    fn greet_runner(&self, spawned: Spawned) -> Result<Runner, String> {
        let Spawned { starting, mut child, mut input, mut output } = spawned;
        write_line(&mut input, &ToRunner::Hello { protocol: RUNNER_PROTOCOL, build: BUILD.into() })
            .map_err(|e| format!("the runner does not answer: {e}"))?;
        match read_line::<FromRunner>(&mut output, MAX_LINE) {
            Ok(Some(FromRunner::Hello { protocol, build }))
                if protocol == RUNNER_PROTOCOL && build == BUILD => {}
            other => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("the runner is not of this build: {other:?}"));
            }
        }
        // The process start (to its handshake) is start-up of the first attempt it runs.
        let mut process_start = Some(millis(starting.elapsed()));
        let id = self.next_runner.fetch_add(1, Ordering::Relaxed);
        let sender = self.sender.clone();
        let kept_gpu = Arc::new(AtomicU64::new(0));
        let reader_kept_gpu = Arc::clone(&kept_gpu);
        let reader = std::thread::spawn(move || {
            loop {
                match read_line::<FromRunner>(&mut output, MAX_LINE) {
                    Ok(Some(FromRunner::End {
                        attempt,
                        outcome,
                        wall_ms,
                        cpu_ms,
                        gpu_ms,
                        gpu_pass_ms,
                        variant,
                        read_bytes,
                        written_bytes,
                        peak_memory_bytes,
                        base_memory_bytes,
                        startup_ms,
                        files_created,
                        syncs,
                        sync_ms,
                        io_ms,
                        device_wait_ms,
                        device_ms,
                        kept_gpu_bytes,
                    })) => {
                        let Some((job, attempt)) = parse_attempt_name(&attempt) else { continue };
                        // Set before the end is sent: when the worker sees the runner idle, it
                        // sees what it keeps.
                        reader_kept_gpu.store(kept_gpu_bytes, Ordering::Relaxed);
                        let end = attempt_end(*outcome);
                        let runner_started = process_start.is_some();
                        let startup_ms = match (process_start.take(), startup_ms) {
                            (None, s) => s,
                            (Some(p), s) => Some(p.saturating_add(s.unwrap_or(0))),
                        };
                        let usage = Some(Usage {
                            wall_ms,
                            cpu_ms,
                            gpu_ms,
                            gpu_pass_ms,
                            variant,
                            read_bytes,
                            written_bytes,
                            peak_memory_bytes,
                            base_memory_bytes,
                            reserved_memory_bytes: None,
                            startup_ms,
                            runner_started,
                            files_created,
                            syncs,
                            sync_ms,
                            io_ms,
                            device_wait_ms,
                            device_ms,
                        });
                        let _ = sender.send((Some(id), Finished { job, attempt, end, usage }));
                    }
                    Ok(Some(FromRunner::Hello { .. })) => {}
                    Ok(None) | Err(_) => {
                        // The runner stopped: `wait` reports the attempt it ran, if any.
                        let stopped = Finished {
                            job: JobId(0),
                            attempt: RUNNER_STOPPED,
                            end: AttemptEnd::Released,
                            usage: None,
                        };
                        let _ = sender.send((Some(id), stopped));
                        return;
                    }
                }
            }
        });
        let vouch = Vouch::new(ProcessIdentity::of(child.id()));
        let floor = memory::resident(child.id()).unwrap_or(0);
        Ok(Runner {
            id,
            child,
            input: Some(input),
            reader: Some(reader),
            busy: None,
            gpu: false,
            device: None,
            vouch,
            watch: memory::Watch::default(),
            floor,
            kept_gpu,
        })
    }
}

/// Parses `j<job>-a<attempt>`.
fn parse_attempt_name(name: &str) -> Option<(JobId, AttemptId)> {
    let (job, attempt) = name.strip_prefix('j')?.split_once("-a")?;
    Some((JobId(job.parse().ok()?), AttemptId(attempt.parse().ok()?)))
}

impl Executor for Worker {
    fn free_slots(&self) -> usize {
        self.slots.saturating_sub(self.running.lock().map(|r| *r).unwrap_or(self.slots))
    }

    fn budget(&self) -> Option<Resources> {
        Some(self.admission.budget)
    }

    fn free(&self) -> Option<Resources> {
        let (used, holders) = self.reservations_now();
        Some(self.live_budget(&holders, false).minus(&used))
    }

    fn free_devices(&self) -> Vec<(String, Resources)> {
        if self.admission.gpus.len() < 2 {
            return Vec::new();
        }
        match self.workstation.as_ref().map(Workstation::reservations) {
            Some(Ok(list)) => admission::devices_free(
                &self.admission.gpus,
                list.iter().map(|r| (&r.resources, r.device.as_deref())),
            ),
            None | Some(Err(_)) => {
                let reserved =
                    self.reserved.lock().map(|r| r.values().cloned().collect::<Vec<_>>()).unwrap_or_default();
                admission::devices_free(&self.admission.gpus, reserved.iter().map(|(r, d)| (r, d.as_deref())))
            }
        }
    }

    fn memory_note(&self) -> Option<String> {
        self.lowered.lock().ok().and_then(|n| n.clone())
    }

    fn held_elsewhere(&self) -> Vec<String> {
        let Some(Ok(list)) = self.workstation.as_ref().map(Workstation::reservations) else {
            return Vec::new();
        };
        let mine = self.reserved.lock().map(|r| r.keys().cloned().collect::<Vec<_>>()).unwrap_or_default();
        list.iter()
            .filter(|r| !mine.contains(&r.key))
            .map(|r| {
                let m = |bytes: u64| bytes >> 20;
                let res = &r.resources;
                format!(
                    "process {} holds {} (cpu {}, memory {} MiB, gpu {}, gpu memory {} MiB)",
                    r.holder.pid,
                    r.key,
                    res.cpu,
                    m(res.memory),
                    res.gpu,
                    m(res.gpu_memory_held())
                )
            })
            .collect()
    }

    fn start(&self, assignments: Vec<Assignment>) {
        if let Ok(mut r) = self.running.lock() {
            *r += assignments.len();
        }
        let message = |a: &Assignment| {
            let (gpu, lock) = self.gpu_of(a);
            let gpu_lock =
                self.admission.record.as_deref().and_then(std::path::Path::parent).map(|d| d.join(lock));
            message_of(
                a,
                &self.node,
                &self.store,
                (&self.confine, self.confine_write.as_deref()),
                &gpu,
                gpu_lock.as_deref(),
                self.scratch.as_ref(),
            )
        };
        match &self.mode {
            Mode::Threads { cancels, tasks } => {
                // The runner of a thread is this process.
                let me = ProcessIdentity::current();
                for (assignment, ()) in self.admit(assignments.into_iter().map(|a| (a, me, ())).collect()) {
                    let message = message(&assignment);
                    let cancel = Arc::new(AtomicBool::new(false));
                    if let Ok(mut c) = cancels.lock() {
                        c.insert((assignment.job, assignment.attempt), cancel.clone());
                    }
                    let sender = self.sender.clone();
                    let (job, attempt) = (assignment.job, assignment.attempt);
                    let handle = std::thread::spawn(move || {
                        // In threads of the host the process clock counts every task: wall time only.
                        let started = Instant::now();
                        let (outcome, used) = run_task(&message, cancel);
                        let end = attempt_end(outcome);
                        let wall_ms = millis(started.elapsed());
                        // Tasks side by side in one process: no peak of the task alone.
                        let usage = Some(Usage {
                            wall_ms,
                            cpu_ms: None,
                            gpu_ms: used.gpu.map(|g| g.0),
                            gpu_pass_ms: used.gpu.map(|g| g.1),
                            variant: Some(message.profile.clone()),
                            read_bytes: used.read_bytes,
                            written_bytes: used.written_bytes,
                            peak_memory_bytes: None,
                            base_memory_bytes: None,
                            reserved_memory_bytes: None,
                            startup_ms: used.startup_ms,
                            device_wait_ms: used.device.0,
                            device_ms: used.device.1,
                            ..Usage::default()
                        });
                        let _ = sender.send((None, Finished { job, attempt, end, usage }));
                    });
                    if let Ok(mut t) = tasks.lock() {
                        t.push(handle);
                    }
                }
            }
            Mode::Processes { command, runners: table } => {
                // A runner whose attempt is refused stays idle; the grant goes back.
                for (a, id) in self.admit(self.runners_for(command, table, assignments)) {
                    let sent = table.lock().ok().is_some_and(|mut runners| {
                        let runner = runners.iter_mut().find(|r| r.id == id);
                        runner.map(|r| send_task(r, &a, &message(&a))).is_some()
                    });
                    if !sent {
                        self.release(a.job, a.attempt);
                        self.fail(&a, "no runner".into());
                    }
                }
            }
        }
    }

    fn wait(&self) -> Option<Finished> {
        match self.wait_until(None) {
            Waited::Finished(f) => Some(f),
            Waited::Idle | Waited::TimedOut => None,
        }
    }

    fn wait_for(&self, timeout: Duration) -> Waited {
        self.wait_until(Some(Instant::now() + timeout))
    }

    fn stop(&self, job: JobId, attempt: AttemptId) {
        match &self.mode {
            Mode::Threads { cancels, .. } => {
                if let Some(c) = cancels.lock().ok().and_then(|c| c.get(&(job, attempt)).cloned()) {
                    c.store(true, Ordering::Relaxed);
                }
            }
            Mode::Processes { runners, .. } => {
                let Ok(mut runners) = runners.lock() else { return };
                let name = format!("j{job}-a{attempt}");
                for r in runners.iter_mut().filter(|r| r.busy == Some((job, attempt))) {
                    if let Some(input) = r.input.as_mut() {
                        let _ = write_line(input, &ToRunner::Cancel { attempt: name.clone() });
                    }
                }
            }
        }
    }
}

impl Worker {
    /// Looks at the memory of the busy runners ([`memory`]): when their overruns no longer fit
    /// what the node's memory budget leaves free, the runner most over its reservation is
    /// ended. Its reader thread then reports the stop, and its attempt ends for memory.
    fn watch_memory(&self) {
        let Mode::Processes { runners, .. } = &self.mode else { return };
        let Ok(mut runners) = runners.lock() else { return };
        let mut busy: Vec<usize> = Vec::new();
        for (i, r) in runners.iter_mut().enumerate() {
            if r.busy.is_none() || r.watch.ended.is_some() {
                continue;
            }
            if let Some(resident) = memory::resident(r.child.id()) {
                r.watch.seen = resident.saturating_sub(r.watch.base);
            }
            busy.push(i);
        }
        let watches: Vec<memory::Watch> = busy.iter().map(|&i| runners[i].watch).collect();
        if !watches.iter().any(|w| w.seen > w.reserved) {
            return;
        }
        let room = self.overrun_room();
        let Some(chosen) = memory::to_end(&watches, room) else { return };
        let r = &mut runners[busy[chosen]];
        r.watch.ended = Some(r.watch.seen);
        eprintln!(
            "worker: a runner holds {} MiB for a task that reserved {} MiB, past the node's memory budget: \
             it is ended",
            r.watch.seen >> 20,
            r.watch.reserved >> 20
        );
        let _ = r.child.kill();
    }

    /// What the node's full memory budget leaves free beside the reservations: the room of the
    /// overruns. Not the machine's memory now: a running task is never ended because other
    /// programs took memory (pxc-divi; the system ends one if it must).
    fn overrun_room(&self) -> u64 {
        let used = match self.workstation.as_ref().map(Workstation::reservations) {
            Some(Ok(list)) => list.iter().fold(Resources::default(), |sum, r| sum.plus(&r.resources)),
            None | Some(Err(_)) => self.reserved_here(),
        };
        self.admission.budget.minus(&used).memory
    }

    /// Waits for the next end of an attempt, until `deadline` if one is given.
    fn wait_until(&self, deadline: Option<Instant>) -> Waited {
        loop {
            if self.running.lock().map(|r| *r == 0).unwrap_or(true) {
                return Waited::Idle;
            }
            let Ok(receiver) = self.receiver.lock() else { return Waited::Idle };
            // Runners are watched for their memory while the worker waits for them.
            let watching = matches!(self.mode, Mode::Processes { .. });
            let tick = |d: Duration| if watching { d.min(memory::EVERY) } else { d };
            let received = match deadline {
                None if !watching => receiver.recv().map_err(|_| RecvTimeoutError::Disconnected),
                None => receiver.recv_timeout(memory::EVERY),
                Some(d) => receiver.recv_timeout(tick(d.saturating_duration_since(Instant::now()))),
            };
            drop(receiver);
            let (runner, finished) = match received {
                Ok(r) => r,
                Err(RecvTimeoutError::Timeout) => {
                    let due = self.watched.lock().map(|mut at| {
                        let due = at.elapsed() >= memory::EVERY;
                        if due {
                            *at = Instant::now();
                        }
                        due
                    });
                    if due.unwrap_or(false) {
                        self.watch_memory();
                    }
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        return Waited::TimedOut;
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return Waited::Idle,
            };
            if let (Some(id), Mode::Processes { runners, .. }) = (runner, &self.mode) {
                let Ok(mut runners) = runners.lock() else { return Waited::Idle };
                let Some(index) = runners.iter().position(|r| r.id == id) else { continue };
                let busy = runners[index].busy.take();
                if finished.attempt == RUNNER_STOPPED {
                    // The runner process ended: its attempt (if any) has a node-side end, or a
                    // task-sized one when it was ended for memory ([`memory`]); the slot gets a
                    // new runner when it is next needed.
                    let watch = runners[index].watch;
                    let status = runners.remove(index).end();
                    let Some((job, attempt)) = busy else { continue };
                    if let Ok(mut n) = self.running.lock() {
                        *n = n.saturating_sub(1);
                    }
                    // The runner's end is shown: its reservation ends.
                    self.release(job, attempt);
                    let memory_end = watch.memory_end(memory::killed(status));
                    // The memory of an end for memory goes to the speed history of its class:
                    // the floor of its next reservations (pxc-82zw).
                    let usage = memory_end.map(|used| Usage {
                        peak_memory_bytes: Some(watch.base.saturating_add(used)),
                        base_memory_bytes: Some(watch.base),
                        reserved_memory_bytes: Some(watch.reserved),
                        ..Usage::default()
                    });
                    let end = match memory_end {
                        Some(used) => AttemptEnd::Resource {
                            class: ResourceClass::TaskSized,
                            detail: format!(
                                "the runner was ended for memory: its task held {} MiB, {} MiB reserved",
                                used >> 20,
                                watch.reserved >> 20
                            ),
                            used: Some(used),
                        },
                        None => AttemptEnd::Resource {
                            class: ResourceClass::NodeSide,
                            detail: "the runner process ended".into(),
                            used: None,
                        },
                    };
                    return Waited::Finished(Finished { job, attempt, end, usage });
                }
                if busy != Some((finished.job, finished.attempt)) {
                    // Not the attempt this runner was given: ignore it.
                    runners[index].busy = busy;
                    continue;
                }
                if retires_runner(&finished.end) {
                    eprintln!(
                        "worker: runner {} lost its GPU or could not open it: it is retired, the next GPU attempt \
                         opens the device in a new runner",
                        runners[index].child.id()
                    );
                    runners[index].input = None;
                }
            }
            if let Mode::Threads { cancels, tasks } = &self.mode {
                if let Ok(mut c) = cancels.lock() {
                    c.remove(&(finished.job, finished.attempt));
                }
                if let Ok(mut t) = tasks.lock() {
                    join_finished(&mut t);
                }
            }
            if let Ok(mut n) = self.running.lock() {
                *n = n.saturating_sub(1);
            }
            let mut finished = finished;
            if let Some(usage) = finished.usage.as_mut() {
                let key = self.key(finished.job, finished.attempt);
                usage.reserved_memory_bytes =
                    self.reserved.lock().ok().and_then(|r| r.get(&key).map(|(r, _)| r.memory));
            }
            // The runner (or the task thread) reported the end: the task stopped and freed
            // its buffers; only now its reservation ends, also after a cancel.
            self.release(finished.job, finished.attempt);
            return Waited::Finished(finished);
        }
    }
}

/// Whether a runner whose attempt ended with `end` is retired (pxc-i42u): a node-side end from
/// a runner (its device was lost, or it could not open it) leaves the process in a state of its
/// own: the driver can refuse a new device there while the old one lives on in it (a DirectX 12
/// device is one per adapter and process), and a backend that failed is not called again in it
/// ([`parallaxcraft_gpu::device::Quarantine`]). Kept warm, it would fail each GPU attempt it
/// gets; a new runner opens the device anew (plans/fv/jobs.md §4.3).
fn retires_runner(end: &AttemptEnd) -> bool {
    matches!(end, AttemptEnd::Resource { class: ResourceClass::NodeSide, .. })
}

/// A runner process before its handshake.
struct Spawned {
    starting: Instant,
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

/// The variable through which glibc reads its tunables, `name=value` pairs separated by `:`.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const GLIBC_TUNABLES: &str = "GLIBC_TUNABLES";

/// The glibc tunables of a runner process, each `(name, value)`:
///
/// - `glibc.malloc.hugetlb=1`: malloc asks for transparent huge pages (`MADV_HUGEPAGE`) for the
///   chunks it maps and the heap it grows, where the system leaves huge pages to the program (THP
///   mode `madvise`; glibc 2.35 and later, older ones ignore it). A task's large buffers then
///   fault in 2 MiB at a time instead of 4 KiB: replayed gopro-415 tasks of C1 to C10 took 79 M
///   page faults to 4 M in C5 propagate and 15 % less CPU there, 7 to 14 % less in C2 features,
///   C3 and C9 decimate, the same bytes, and peaks within 5 % (a runner starts 5 MiB larger)
///   (pxc-tyd3).
/// - `glibc.malloc.mmap_threshold`: a block of at least this size is mapped for itself and given
///   back to the system when freed. Left to itself glibc raises the threshold to the largest
///   block freed so far (up to 32 MiB), and from then on keeps the freed blocks below it in its
///   arenas, out of every reservation: a task's peak held what it had freed before, and the warm
///   device runner kept the heap of its GPU attempts between tasks (pxc-d3x2).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const RUNNER_TUNABLES: [(&str, &str); 2] =
    [("glibc.malloc.hugetlb", "1"), ("glibc.malloc.mmap_threshold", MMAP_THRESHOLD)];

/// The fixed mmap threshold of the runners, in bytes ([`RUNNER_TUNABLES`]): 4 MiB. Too high leaves
/// freed buffers in the arenas, out of the reservation: C6 prepare of gopro-415 at a 4 GiB node
/// (the task of most rounds, 32) peaked at 1.10 of its declared memory on the CPU and 1.06 on the
/// GPU at 8 MiB, 1.05 and 0.97 at 4 MiB, in the same time; with glibc's own rule C8's octree held
/// 0.5 GiB more than at 8 MiB (pxc-d3x2). Too low maps and zeroes buffers afresh at each use: at
/// 1 MiB (1.03 and 0.93 there) phone-28 C1 to C13 took 27 % more page faults and 7 % more CPU, at
/// 4 MiB the same as at 8 (pxc-tjnz). A kind that makes large buffers again and again keeps them
/// for the next use, as the re-filter's grids do, not for the allocator to hold.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const MMAP_THRESHOLD: &str = "4194304";

/// The `GLIBC_TUNABLES` of a runner: the worker's own (`inherited`) with each of
/// [`RUNNER_TUNABLES`] they do not set added (a user's own choice is kept, so
/// `glibc.malloc.hugetlb=0` turns huge pages off).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn runner_tunables(inherited: Option<&str>) -> String {
    let own = inherited.map(str::trim).filter(|t| !t.is_empty());
    let chosen =
        |name: &str| own.is_some_and(|t| t.split(':').any(|pair| pair.split('=').next() == Some(name)));
    let added = RUNNER_TUNABLES
        .iter()
        .filter(|(name, _)| !chosen(name))
        .map(|(name, value)| format!("{name}={value}"));
    own.map(str::to_owned).into_iter().chain(added).collect::<Vec<_>>().join(":")
}

fn spawn_runner(command: &RunnerCommand) -> Result<Spawned, String> {
    let starting = Instant::now();
    // ubs:ignore[rust.security.command-executable] The program is this executable (the CLI passes `current_exe`), never user input.
    let mut child = Command::new(&command.program);
    // The node's memory setting as this process has it (the app's Preferences, the CLI's flag):
    // the runner's reads keep within the same budget.
    if let Ok(Some(bytes)) = admission::memory_setting() {
        child.env(admission::MEMORY_SETTING_VARIABLE, (bytes as f64 / f64::from(1u32 << 30)).to_string());
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    child.env(GLIBC_TUNABLES, runner_tunables(std::env::var(GLIBC_TUNABLES).ok().as_deref()));
    let mut child = child
        .args(&command.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("the runner {} cannot start: {e}", command.program.display()))?;
    let input = child.stdin.take().ok_or("the runner has no input pipe")?;
    let output = child.stdout.take().ok_or("the runner has no output pipe")?;
    Ok(Spawned { starting, child, input, output: BufReader::new(output) })
}

fn send_task(r: &mut Runner, a: &Assignment, message: &TaskMessage) {
    r.busy = Some((a.job, a.attempt));
    let base = memory::resident(r.child.id()).unwrap_or(0);
    r.watch = memory::Watch { reserved: a.resources.memory, base, ..memory::Watch::default() };
    if message.profile != parallaxcraft_jobs::CPU_PROFILE {
        r.gpu = true;
        r.device = Some(message.gpu.clone());
    }
    // A failed write means the runner stopped: its reader thread reports the attempt. (A chosen
    // runner is never retired: it has its input.)
    if let Some(input) = r.input.as_mut() {
        let _ = write_line(input, &ToRunner::Task(Box::new(message.clone())));
    }
}

impl Drop for Worker {
    /// Stops what still runs and waits for it: runner processes end at the end of their input;
    /// task threads are cancelled.
    fn drop(&mut self) {
        match &self.mode {
            Mode::Processes { runners, .. } => {
                if let Ok(mut runners) = runners.lock() {
                    runners.drain(..).for_each(|r| {
                        r.end();
                    });
                }
            }
            Mode::Threads { cancels, tasks } => {
                if let Ok(c) = cancels.lock() {
                    c.values().for_each(|c| c.store(true, Ordering::Relaxed));
                }
                if let Ok(mut t) = tasks.lock() {
                    for h in t.drain(..) {
                        let _ = h.join();
                    }
                }
            }
        }
        // Every runner and task thread has ended: their reservations end.
        let keys: Vec<String> = self.reserved.lock().map(|r| r.keys().cloned().collect()).unwrap_or_default();
        if let Some(ws) = &self.workstation {
            let _ = ws.release(&keys);
        }
    }
}

/// The variable of the test stop of a runner process.
pub const TEST_STOP_VARIABLE: &str = "PARALLAXCRAFT_TEST_RUNNER_STOP";

/// The test stop of a runner process, for the real-runner cases of
/// `worker_stop_at_each_crash_point_is_safe` (plans/fv/jobs.md §4.6): with
/// [`TEST_STOP_VARIABLE`] set to `<when>,...:<marker prefix>`, a runner ends at each `when`
/// (`after-output`: the task's outputs are in the store and its end is not sent; `after-end`:
/// the end is sent) with no clean-up, as a killed process, if it is the one that creates the
/// marker file `<marker prefix>.<when>`: each stop happens once. Nothing sets the variable
/// outside the tests.
fn test_stop(when: &str) {
    let Ok(value) = std::env::var(TEST_STOP_VARIABLE) else { return };
    let Some((at, prefix)) = value.split_once(':') else { return };
    if at.split(',').any(|a| a == when)
        && std::fs::OpenOptions::new().write(true).create_new(true).open(format!("{prefix}.{when}")).is_ok()
    {
        std::process::exit(9);
    }
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// The CPU time of this process so far (all its threads).
#[cfg(unix)]
fn process_cpu() -> Option<Duration> {
    let t = rustix::time::clock_gettime(rustix::time::ClockId::ProcessCPUTime);
    let secs = u64::try_from(t.tv_sec).ok()?;
    let nanos = u32::try_from(t.tv_nsec).ok()?;
    Some(Duration::new(secs, nanos))
}

/// No process clock here: the CPU time comes from `sysinfo` (Windows).
#[cfg(not(unix))]
fn process_cpu() -> Option<Duration> {
    sysinfo_cpu()
}

/// The CPU time of this process so far, through `sysinfo`: one refresh of this pid, CPU only (a
/// query of every process would cost a snapshot on Windows, pxc-mdif).
#[cfg(any(test, not(unix)))]
fn sysinfo_cpu() -> Option<Duration> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return None;
    }
    let pid = Pid::from_u32(std::process::id());
    let mut system = System::new();
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        false,
        ProcessRefreshKind::nothing().with_cpu(),
    );
    system.process(pid).map(|p| Duration::from_millis(p.accumulated_cpu_time()))
}

/// The runner process: answers the handshake, runs tasks one after the other, stops a task on
/// a cancel, and ends when its input pipe closes (the worker ended): a task that still runs is
/// cancelled and the runner waits for it to stop. Returns the exit code.
pub fn runner_main() -> i32 {
    // A parallel loop outside a task's pool would use the global pool: it gets one thread, so
    // nothing in a runner goes above its reservation. (It fails only when already built.)
    let _ = rayon::ThreadPoolBuilder::new().num_threads(1).build_global();
    let stdout = Arc::new(Mutex::new(std::io::stdout()));
    let send = |message: &FromRunner| -> bool {
        stdout.lock().map(|mut out| write_line(&mut *out, message).is_ok()).unwrap_or(false)
    };
    let mut input = BufReader::new(std::io::stdin());
    let cancels: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let busy = Arc::new(Mutex::new(()));
    let mut tasks: Vec<JoinHandle<()>> = Vec::new();
    let stop = |tasks: Vec<JoinHandle<()>>, code: i32| {
        if let Ok(c) = cancels.lock() {
            c.values().for_each(|c| c.store(true, Ordering::Relaxed));
        }
        for t in tasks {
            let _ = t.join();
        }
        code
    };
    loop {
        join_finished(&mut tasks);
        // A task can name every pair of the photo set: its line has the machine's read budget.
        let message = match read_line::<ToRunner>(&mut input, READ_BUDGET.bytes) {
            Ok(Some(m)) => m,
            // End of input: the worker is gone.
            Ok(None) => return stop(tasks, 0),
            Err(_) => return stop(tasks, 2),
        };
        match message {
            ToRunner::Hello { .. } => {
                if !send(&FromRunner::Hello { protocol: RUNNER_PROTOCOL, build: BUILD.into() }) {
                    return stop(tasks, 2);
                }
            }
            ToRunner::Cancel { attempt } => {
                if let Some(c) = cancels.lock().ok().and_then(|c| c.get(&attempt).cloned()) {
                    c.store(true, Ordering::Relaxed);
                }
            }
            ToRunner::Task(task) => {
                let cancel = Arc::new(AtomicBool::new(false));
                if let Ok(mut c) = cancels.lock() {
                    c.insert(task.attempt.clone(), cancel.clone());
                }
                let (stdout, cancels, busy) = (stdout.clone(), cancels.clone(), busy.clone());
                tasks.push(std::thread::spawn(move || {
                    // One task at a time: the next waits for this one.
                    let _turn = busy.lock();
                    // One task at a time in this process: the process clock and the process's
                    // file work are the task's.
                    let (started, cpu_before, io_before) = (Instant::now(), process_cpu(), io_counts::now());
                    let reset = usage::peak::reset();
                    // Just after the reset the mark is what the runner holds now.
                    let base_memory_bytes = if reset { usage::peak::read() } else { None };
                    let (outcome, used) = run_task(&task, cancel);
                    let wall_ms = millis(started.elapsed());
                    let cpu_ms = process_cpu().zip(cpu_before).map(|(b, a)| millis(b.saturating_sub(a)));
                    let peak_memory_bytes = if reset { usage::peak::read() } else { None };
                    let io = io_counts::now().since(&io_before);
                    usage::trace_io(&task.attempt, &io);
                    test_stop("after-output");
                    if let Ok(mut c) = cancels.lock() {
                        c.remove(&task.attempt);
                    }
                    let end = FromRunner::End {
                        attempt: task.attempt.clone(),
                        outcome: Box::new(outcome),
                        wall_ms,
                        cpu_ms,
                        gpu_ms: used.gpu.map(|g| g.0),
                        gpu_pass_ms: used.gpu.map(|g| g.1),
                        variant: Some(task.profile.clone()),
                        read_bytes: used.read_bytes,
                        written_bytes: used.written_bytes,
                        peak_memory_bytes,
                        base_memory_bytes,
                        startup_ms: used.startup_ms,
                        files_created: io.created.n,
                        syncs: io.syncs().n,
                        sync_ms: io.syncs().us / 1000,
                        io_ms: io.total_us() / 1000,
                        device_wait_ms: used.device.0,
                        device_ms: used.device.1,
                        kept_gpu_bytes: kept_gpu_bytes(),
                    };
                    if let Ok(mut out) = stdout.lock() {
                        let _ = write_line(&mut *out, &end);
                        let _ = out.flush();
                    }
                    test_stop("after-end");
                }));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `sysinfo` CPU time (the non-unix source of the record's `cpu_ms`) grows with a busy loop.
    #[test]
    fn sysinfo_cpu_grows_with_work() {
        let Some(before) = sysinfo_cpu() else { return };
        let start = Instant::now();
        let mut x = 0u64;
        while start.elapsed() < Duration::from_millis(400) {
            x = std::hint::black_box(x.wrapping_add(1));
        }
        let after = sysinfo_cpu().expect("second reading");
        assert!(after.saturating_sub(before) >= Duration::from_millis(100), "{before:?} -> {after:?}");
    }

    /// A runner gets malloc's huge pages and fixed mmap threshold beside the tunables the worker
    /// was given, and a user's own choice of either (also `hugetlb=0`, off) is kept (pxc-tyd3,
    /// pxc-d3x2).
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn runner_tunables_add_ours_and_keep_a_users_choice() {
        let ours = format!("glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold={MMAP_THRESHOLD}");
        assert_eq!(runner_tunables(None), ours);
        assert_eq!(runner_tunables(Some("")), ours);
        assert_eq!(
            runner_tunables(Some("glibc.malloc.mmap_threshold=1048576")),
            "glibc.malloc.mmap_threshold=1048576:glibc.malloc.hugetlb=1"
        );
        assert_eq!(
            runner_tunables(Some("glibc.malloc.arena_max=2:glibc.malloc.hugetlb=0")),
            format!(
                "glibc.malloc.arena_max=2:glibc.malloc.hugetlb=0:glibc.malloc.mmap_threshold={MMAP_THRESHOLD}"
            )
        );
    }

    /// Kept runner memory never by itself keeps a task from starting, and a warm runner stays warm
    /// while the attempts fit (pxc-dncb; plans/fv/jobs.md §4.7): nothing is retired while they fit;
    /// else the idle runners not chosen go first, the one that keeps the most first, and a chosen
    /// warm runner only when they do not free enough.
    #[test]
    fn kept_runner_memory_is_freed_only_when_needed() {
        let gib = |g: u64| g << 30;
        // 4 GiB free now; runner 1 is chosen and keeps 3 GiB, 2 and 3 are not and keep 1 and 2.
        let keeping = vec![(true, gib(3), 1), (false, gib(1), 2), (false, gib(2), 3)];
        let room = |freed: u64| gib(4) + freed;
        assert!(to_retire(keeping.clone(), gib(4), room).is_empty(), "it fits: the runners stay warm");
        assert_eq!(to_retire(keeping.clone(), gib(6), room), [3]);
        assert_eq!(to_retire(keeping.clone(), gib(7), room), [3, 2]);
        assert_eq!(to_retire(keeping.clone(), gib(9), room), [3, 2, 1], "the chosen one last");
        assert_eq!(
            to_retire(keeping.clone(), gib(20), room),
            [3, 2, 1],
            "all it can, then admission refuses"
        );

        // On unified memory an attempt's GPU memory is in the same pool (pxc-g952s: left out here,
        // the warm runner stayed, admission refused the attempt, and it was granted again at once).
        let task = Resources::cpu(4, gib(3), 0).with_gpu(1, gib(3));
        let own = Resources::cpu(8, gib(40), 0);
        let asked = |full: &Resources| memory_asked([&task].into_iter(), full);
        assert!(to_retire(keeping.clone(), asked(&own.with_gpu(4, gib(12))), room).is_empty());
        assert_eq!(to_retire(keeping, asked(&own.unified_gpu(4, gib(12))), room), [3]);
    }

    /// Device memory that idle runners keep (a kind's device index, pxc-lvzp) counts against the
    /// node's GPU memory beside the reservations (plans/fv/platform.md §3.6 "Warm runners"): a GPU
    /// attempt that fits beside it keeps them warm; one that does not retires the runner that keeps
    /// the most first, until it fits; a lease task counts its lease memory once. Catches kept
    /// device memory left out of the count (the device then runs out mid-task) or freed while it fits.
    #[test]
    fn kept_device_memory_counts_until_a_gpu_attempt_needs_it() {
        let gib = |g: u64| g << 30;
        let budget = Resources::cpu(32, gib(64), 0).with_gpu(Resources::GPU_PLACES, gib(12));
        let free = budget.minus(&Resources::cpu(0, 0, 0).with_gpu(1, gib(4)));
        // Runners 2 and 3 keep 1 and 3 GiB on the device: 8 GiB left, 4 of it kept.
        let keeping = vec![(false, gib(1), 2), (false, gib(3), 3)];
        let task = |g: u64| Resources::cpu(4, gib(2), 0).with_gpu(1, gib(g));
        assert!(kept_gpu_to_retire(keeping.clone(), &task(4), &free).is_empty(), "it fits beside them");
        assert_eq!(kept_gpu_to_retire(keeping.clone(), &task(5), &free), [3]);
        assert_eq!(kept_gpu_to_retire(keeping.clone(), &task(4).plus(&task(4)), &free), [3, 2]);
        let lease = Resources { gpu_lease_memory: gib(4), ..Resources::cpu(4, gib(2), 0).with_gpu(1, 0) };
        assert!(kept_gpu_to_retire(keeping.clone(), &lease.plus(&lease), &free).is_empty(), "the lease once");
        assert_eq!(
            kept_gpu_to_retire(keeping, &task(20), &free),
            [3, 2],
            "all it can, then admission refuses"
        );
    }

    /// Another program takes memory during a job (pxc-divi; the reference app on 2026-12-11):
    /// the free memory the coordinator grants by falls, so the next grant waits, and the worker
    /// says why; the room of the running tasks' overruns is the full budget's, so no running task
    /// is ended for it; when the program frees its memory, the budget is whole again.
    #[test]
    fn memory_that_others_take_delays_new_tasks_and_is_reported() {
        let gib = |g: u64| g << 30;
        let machine = Arc::new(Mutex::new(MachineMemory { total: gib(64), available: gib(60) }));
        let full = Resources::cpu(8, gib(40), gib(1));
        let worker = Worker::threads("n", "s", 8)
            .with_admission(Admission { budget: full, record: None, gpus: Vec::new() })
            .with_machine(MachineWatch::Given(Arc::clone(&machine)));
        worker.reserved.lock().unwrap().insert("running".into(), (Resources::cpu(1, gib(10), 0), None));
        assert_eq!(worker.free().unwrap().memory, gib(30));
        assert_eq!(worker.memory_note(), None);
        let room = worker.overrun_room();

        // The program takes 44 GiB: a task of 8 GiB no longer fits what is free.
        machine.lock().unwrap().available = gib(16);
        let free = worker.free().unwrap();
        assert!(!Resources::cpu(1, gib(8), 0).fits(&free), "{free:?}");
        let note = worker.memory_note().expect("the worker says why");
        assert!(note.contains("other programs") && note.contains("64.0 GiB"), "{note}");
        assert_eq!(worker.overrun_room(), room, "running tasks keep the full budget's room");
        assert_eq!(worker.reserved_here().memory, gib(10), "the running task's reservation stays");

        machine.lock().unwrap().available = gib(60);
        assert_eq!(worker.free().unwrap().memory, gib(30));
        assert_eq!(worker.memory_note(), None);
    }
}
