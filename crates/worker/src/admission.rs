//! Admission on the worker (plans/fv/jobs.md §4.7 "Admission on the worker", "Admission across
//! processes"; plans/fv/platform.md §3.9): a task starts only when its reservation fits the free
//! resources of the whole workstation, across all project processes.
//!
//! - [`Admission`]: the budget of the node (CPU slots, memory, scratch) and where the
//!   workstation record is.
//! - [`Workstation`]: one record file in the user's app data with the live reservations of
//!   every project process. The check of the free resources and the new reservation are one
//!   step under the operating-system lock of its lock file. Each reservation names its holder
//!   (the runner) by a [`ProcessIdentity`] that tells it from a later process with the same
//!   process id; a reservation stays until its holder releases it after the runner's end, or
//!   until the end of that process is shown (a process id alone is no proof). Every locked
//!   step drops the reservations whose holder has ended, so a restart reads the outstanding
//!   reservations before it admits new work. The holders that this process vouches for (itself,
//!   its runners while it holds them: [`Vouch`]) are not asked of the system; the others are
//!   asked in one query per step (pxc-mdif: a query per holder took a snapshot of every
//!   process on Windows, and serialised the task starts of C2). New reservations are flushed
//!   before their runners get work, all those of one pass in one step; an ended one is taken out
//!   without a flush (pxc-kao0: a flush for each start and each end was most of C2's wall time).
//!   A system stop can bring an ended one back or tear the record, and both are harmless: no
//!   holder lives on after it.
//! - With no record (tests run tasks in threads), the reservations of this process only.
//!
//! Choices where the plan is silent (plans/fv/jobs.md §10 MVP-00c): the CPU budget is the slot
//! count of the worker; the memory budget is the physical memory less the room for the GUI, the
//! coordinator, and the system ([`system_floor`]; 16 GiB assumed where the system does not
//! report it, D14.8: 12 GiB), and while a job runs, less what other programs use now
//! ([`LiveMemory`], pxc-divi); the scratch budget is the free space of the scratch folder's disk
//! less the reserve the scratch cache keeps ([`Admission::with_scratch_disk`]; 32 GiB where the
//! system does not tell); an idle runner
//! holds no reservation (a runner keeps no large buffers between tasks; one that ran a GPU
//! attempt keeps its device and compiled pipelines, and frees its GPU buffers at the end of
//! each attempt; one whose last attempt was a C5 filter keeps that task's decoded maps for the
//! next, at most `c05_depth::KEPT_BYTES`, and one whose last attempt was a C10 colour task on the
//! GPU keeps its scene and device index for the next of the same scene; both are dropped when
//! it starts any other attempt, and the worker counts what an idle runner keeps, on the host and
//! on the device, and retires it when an attempt needs that memory).

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use parallaxcraft_store::memory::{ASSUMED_MEMORY, physical_memory};
use parallaxcraft_types::Resources;
use serde::{Deserialize, Serialize};

/// The scratch budget of a node whose disk does not tell its free space (a choice where the plan
/// is silent).
pub const DEFAULT_SCRATCH: u64 = 32 << 30;

/// How long a locked step waits for the lock of the workstation record.
const LOCK_WAIT: Duration = Duration::from_secs(10);

/// One GPU slot of a node (plans/fv/jobs.md §4.7 "GPU slots"): one physical GPU with
/// [`Resources::GPU_PLACES`] and its own GPU-memory budget, its own device lease and runners.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSlot {
    /// The device line, as the grants and the speed classes name it.
    pub name: String,
    /// The `gpu` setting text that opens this one device: its id, with the backend the run
    /// opened it through pinned (`<id>@<backend>`).
    pub setting: String,
    /// Its GPU-memory budget in bytes.
    pub memory: u64,
}

impl GpuSlot {
    /// Its whole GPU side: its places and its memory.
    pub fn budget(&self) -> Resources {
        Resources::default().with_gpu(Resources::GPU_PLACES, self.memory)
    }

    /// The name of its device lease's lock file in the folder of the workstation record
    /// ([`crate::device`]): one per physical device, so two runs that name it by id, by name or
    /// by `auto` hold one lease.
    pub fn lock_file(&self) -> String {
        crate::device::lock_file_of(parallaxcraft_gpu::setting::pinned_backend(&self.setting).0)
    }
}

/// The GPU side of a reservation (its places, GPU memory and lease memory).
pub fn gpu_side(r: &Resources) -> Resources {
    Resources {
        gpu: r.gpu,
        gpu_memory: r.gpu_memory,
        gpu_lease_memory: r.gpu_lease_memory,
        ..Resources::default()
    }
}

/// What is free of each of `slots` beside `held` (reservations with the device each is on), in
/// the slots' order: its GPU side less the GPU side of the reservations on it.
pub fn devices_free<'a>(
    slots: &[GpuSlot],
    held: impl IntoIterator<Item = (&'a Resources, Option<&'a str>)> + Clone,
) -> Vec<(String, Resources)> {
    slots
        .iter()
        .map(|slot| {
            let used = held
                .clone()
                .into_iter()
                .filter(|(_, d)| *d == Some(slot.name.as_str()))
                .fold(Resources::default(), |sum, (r, _)| sum.plus(&gpu_side(r)));
            (slot.name.clone(), slot.budget().minus(&used))
        })
        .collect()
}

/// Why `r` on `device` does not fit what `free` leaves of the node's GPU slots (several:
/// [`devices_free`]); `None` when it fits, has no GPU side, or the device is not one of them.
fn device_shortfall(free: &[(String, Resources)], r: &Resources, device: Option<&str>) -> Option<String> {
    let (name, left) = free.iter().find(|(name, _)| Some(name.as_str()) == device)?;
    gpu_side(r).shortfall(left).map(|s| format!("{s} (on {name})"))
}

/// The budget of a worker and its workstation record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admission {
    /// The full budget of the node: a task must fit it to run at all.
    pub budget: Resources,
    /// The workstation record; `None`: the reservations of this process only.
    pub record: Option<PathBuf>,
    /// The GPU slots of the node, one per physical GPU of the run's `gpu` setting; empty: no GPU
    /// or one that the budget alone describes (the tests).
    pub gpus: Vec<GpuSlot>,
}

impl Admission {
    /// The default budget of a node with `slots` CPU slots (at most the node setting
    /// [`SLOTS_SETTING_VARIABLE`]), with no workstation record.
    pub fn defaults(slots: usize) -> Self {
        let slots = match slots_setting() {
            Ok(Some(n)) => slots.min(n),
            Ok(None) | Err(_) => slots,
        };
        let cpu = u32::try_from(slots.max(1)).unwrap_or(u32::MAX);
        Self {
            budget: Resources::cpu(cpu, default_memory(), DEFAULT_SCRATCH),
            record: None,
            gpus: Vec::new(),
        }
    }

    /// The default budget with the workstation record in the user's app data
    /// (`$PARALLAXCRAFT_DATA_DIR`, else the platform's data folder).
    pub fn workstation(slots: usize) -> Self {
        Self {
            record: app_data_dir().map(|d| d.join("workstation").join("reservations.toml")),
            ..Self::defaults(slots)
        }
    }

    /// This budget with the scratch of the disk of `folder` (no fixed caps): its free space less
    /// `reserve`, else the reserve the scratch cache keeps by default
    /// ([`parallaxcraft_store::scratch::default_reserve`]). Unchanged where the system does not
    /// tell the space.
    pub fn with_scratch_disk(mut self, folder: &Path, reserve: Option<u64>) -> Self {
        use parallaxcraft_store::scratch::{default_reserve, disk_space};
        if let Some(disk) = existing(folder).and_then(disk_space) {
            let reserve = reserve.unwrap_or_else(|| default_reserve(disk.total));
            self.budget.scratch = disk.free.saturating_sub(reserve);
        }
        self
    }

    /// This budget with the GPU of the node: the [`Resources::GPU_PLACES`] of the one physical
    /// GPU, shared by the GPU tasks in flight, which each hold the device only for their device
    /// part ([`crate::device`]; plans/fv/jobs.md §4.7 "GPU slots", plans/speed.md §S3 "Who holds
    /// the GPU when"), and its GPU-memory budget. Without it the budget has no GPU, and a GPU
    /// variant never fits: its task runs its CPU variant.
    pub fn with_gpu(mut self, memory: u64) -> Self {
        self.budget = self.budget.with_gpu(Resources::GPU_PLACES, memory);
        self
    }

    /// This budget with the GPU slots `gpus` (plans/fv/jobs.md §4.7 "GPU slots"): one is
    /// [`Admission::with_gpu`] with its name; several are one slot per physical GPU, each with
    /// its places and its GPU-memory budget, and a GPU task's reservation fits one of them.
    pub fn with_gpus(mut self, gpus: Vec<GpuSlot>) -> Self {
        let memories: Vec<u64> = gpus.iter().map(|g| g.memory).collect();
        self.budget = self.budget.with_gpus(&memories);
        self.gpus = gpus;
        self
    }

    /// The GPU slot of a device line, when the node has it.
    pub fn gpu_slot(&self, name: &str) -> Option<&GpuSlot> {
        self.gpus.iter().find(|g| g.name == name)
    }

    /// [`Admission::with_gpu`] for a GPU that shares the system memory (unified memory: Apple
    /// silicon, an integrated GPU; plans/fv/jobs.md §4.7 "no memory is counted twice"): one pool,
    /// the system budget, that the GPU and the CPU reservations share by what runs
    /// ([`Resources::unified`]), never split in advance (pxc-divi); `memory` (the GPU setting,
    /// probe or table) caps only the GPU side.
    pub fn with_unified_gpu(mut self, memory: u64) -> Self {
        self.budget = self.budget.unified_gpu(Resources::GPU_PLACES, memory);
        self
    }
}

/// The user's app data folder of ParallaxCraft.
pub fn app_data_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = env("PARALLAXCRAFT_DATA_DIR") {
        return Some(dir);
    }
    if cfg!(windows) {
        return env("APPDATA").map(|d| d.join("ParallaxCraft"));
    }
    if cfg!(target_os = "macos") {
        return env("HOME").map(|h| h.join("Library/Application Support/ParallaxCraft"));
    }
    env("XDG_DATA_HOME")
        .or_else(|| env("HOME").map(|h| h.join(".local/share")))
        .map(|d| d.join("parallaxcraft"))
}

/// The memory the system could give a new task now, where it reports it (Linux: `MemAvailable`
/// of `/proc/meminfo`): what the user's own programs and the idle runners leave.
#[cfg(target_os = "linux")]
pub fn available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    let free = kib.checked_mul(1024)?;
    // Inside a cgroup limit: what is left of the limit, if that is less (pxc-ckgm).
    Some(
        parallaxcraft_store::memory::cgroup_limit()
            .map_or(free, |(limit, used)| free.min(limit.saturating_sub(used))),
    )
}

/// The memory the system could give a new task now (macOS, Windows, FreeBSD: through `sysinfo`).
#[cfg(not(target_os = "linux"))]
pub fn available_memory() -> Option<u64> {
    use sysinfo::{MemoryRefreshKind, RefreshKind, System};
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return None;
    }
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    Some(system.available_memory()).filter(|&free| free > 0)
}

pub use parallaxcraft_store::memory::{MEMORY_SETTING_VARIABLE, parse_memory_setting};

/// The node setting that lowers the CPU slots (plans/fv/jobs.md §4.7): a count, or empty or
/// `auto` for the cores of the machine. The threads of the tasks together keep within it, so a run
/// at a small setting behaves as a machine with that many cores would (pxc-76jb).
pub const SLOTS_SETTING_VARIABLE: &str = "PARALLAXCRAFT_SLOTS";

/// The node settings that this process was given (the app's Preferences, the CLI's flags), over
/// the variables: memory in bytes, CPU slots.
static GIVEN_MEMORY: Mutex<Option<u64>> = Mutex::new(None);
static GIVEN_SLOTS: Mutex<Option<usize>> = Mutex::new(None);

/// Gives this process the memory setting in bytes: it holds over [`MEMORY_SETTING_VARIABLE`];
/// `None`: the variable decides again. The next job's budget follows it.
pub fn set_memory_setting(bytes: Option<u64>) {
    *GIVEN_MEMORY.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = bytes;
}

/// Gives this process the CPU slots setting: it holds over [`SLOTS_SETTING_VARIABLE`]; `None`:
/// the variable decides again. The next job's budget follows it.
pub fn set_slots_setting(slots: Option<usize>) {
    *GIVEN_SLOTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = slots;
}

/// The CPU slots setting: the one this process was given, else the variable; `None` when
/// neither is set.
pub fn slots_setting() -> Result<Option<usize>, String> {
    if let Some(n) = *GIVEN_SLOTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Ok(Some(n));
    }
    std::env::var(SLOTS_SETTING_VARIABLE).map_or(Ok(None), |text| parse_slots_setting(&text))
}

/// A CPU slots setting: `None` for empty or `auto`; a positive count otherwise.
pub fn parse_slots_setting(text: &str) -> Result<Option<usize>, String> {
    let text = text.trim();
    if text.is_empty() || text == "auto" {
        return Ok(None);
    }
    match text.parse::<usize>() {
        Ok(n) if n > 0 => Ok(Some(n)),
        _ => Err(format!("{SLOTS_SETTING_VARIABLE}={text}: not a positive count or auto")),
    }
}

/// The memory budget of the node: the default ([`machine_memory`]), lowered by the node setting
/// [`MEMORY_SETTING_VARIABLE`] (it never raises it). A setting that is not a number is refused
/// where a run starts ([`memory_setting`]); here it leaves the default.
pub fn default_memory() -> u64 {
    match memory_setting() {
        Ok(Some(bytes)) => bytes.min(machine_memory()),
        Ok(None) | Err(_) => machine_memory(),
    }
}

/// The memory budget of the machine: its physical memory less [`system_floor`]. The stages plan
/// their work by it (and it is in some tasks' parameters), so it follows the machine, never its
/// load of the moment: what other programs use is taken from admission while a job runs
/// ([`LiveMemory`]).
pub fn machine_memory() -> u64 {
    let total = physical_memory().unwrap_or(ASSUMED_MEMORY);
    total - system_floor(total)
}

/// Where the node's memory budget comes from, for a person (the Preferences, `doctor`):
/// `12.0 GiB from the setting`, or the machine's share and the room for the system.
pub fn memory_source() -> String {
    let gib = |v: u64| v as f64 / f64::from(1u32 << 30);
    let machine = machine_memory();
    match (memory_setting(), physical_memory()) {
        (Ok(Some(bytes)), _) if bytes < machine => format!("{:.1} GiB from the setting", gib(bytes)),
        (_, Some(total)) => format!(
            "{:.1} GiB of {} {:.1} GiB ({:.1} GiB for the system), less what other \
             programs use while a job runs",
            gib(machine),
            if parallaxcraft_store::memory::physical_memory_source() == "cgroup" {
                "the memory limit of"
            } else {
                "this computer's"
            },
            gib(total),
            gib(system_floor(total))
        ),
        (_, None) => {
            format!("{:.1} GiB (the system does not report its memory: 16 GiB assumed)", gib(machine))
        }
    }
}

/// The least room left to the system, the GUI, and the coordinator beside the tasks: a quarter of
/// a machine up to the smallest workstation (D14.8: 16 GB, 12 GiB for the tasks), and a
/// sixteenth of what a larger one has beyond it (64 GB: 57 GiB for the tasks; 184 GB: 169.5 GiB).
/// What the system and other programs use beyond it is measured while a job runs ([`LiveMemory`]).
pub fn system_floor(total: u64) -> u64 {
    const SMALLEST: u64 = 16 << 30;
    if total <= SMALLEST { total / 4 } else { (4 << 30) + (total - SMALLEST) / 16 }
}

/// What the system shows of its memory now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineMemory {
    pub total: u64,
    /// What it could give a new program now (Linux `MemAvailable`).
    pub available: u64,
}

impl MachineMemory {
    /// The memory of this machine now, where the system shows it.
    pub fn now() -> Option<Self> {
        Some(Self { total: physical_memory()?, available: available_memory()? })
    }
}

/// The memory budget of the machine now (pxc-divi; plans/fv/jobs.md §4.7 "The memory budget
/// leaves room for the GUI, the coordinator, and the system"): the physical memory less what
/// this app's own process (the coordinator, the GUI) and the system and other programs use now,
/// with [`headroom`] for the growth of the others until the next look, and never less than
/// [`system_floor`] for them all. The memory of our reservations' holders is ours, not theirs,
/// as far as their reservations cover it ([`Holding`]): their reservations count instead.
///
/// The headroom is for programs this app does not control, at most as much as they use now
/// (pxc-7x6w): this process is measured at every look and the floor is kept for it, so on a node
/// where it is all that runs beside the tasks (a container, a slice of the machine) the tasks get
/// the whole budget they were planned for. With a whole headroom on top of it, a coordinator of
/// 1.8 GiB on an 8 GiB node left 5.2 of the 6 GiB budget, below the tiles planned for 6, and a
/// ready task waited for ever.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveMemory {
    pub total: u64,
    /// What this app's own process uses now (the coordinator, the GUI), beside our holders.
    pub own: u64,
    /// What the system and other programs use now.
    pub others: u64,
    /// What our tasks may use together now.
    pub budget: u64,
}

impl LiveMemory {
    /// From `now`, `ours` (what of the resident memory of the processes that hold reservations
    /// their reservations cover, [`Holding::ours`], and of this worker's idle runners what is
    /// reclaimable) and `own` (the resident memory of this process where no reservation covers
    /// it: 0 where its tasks run in it).
    pub fn of(now: MachineMemory, ours: u64, own: u64) -> Self {
        let used = now.total.saturating_sub(now.available);
        let others = used.saturating_sub(ours).saturating_sub(own);
        let growth = headroom(now.total).min(others);
        let reserve = system_floor(now.total).max(own.saturating_add(others).saturating_add(growth));
        Self { total: now.total, own, others, budget: now.total.saturating_sub(reserve) }
    }

    /// `full` lowered to what the machine holds now (never raised). On unified memory the GPU
    /// side follows ([`Resources::minus`] caps it by the system memory left).
    pub fn limit(&self, full: &Resources) -> Resources {
        Resources { memory: full.memory.min(self.budget), ..*full }
    }

    /// Why the tasks get less than `full` now, for a person; `None` when they do not.
    pub fn note(&self, full: &Resources) -> Option<String> {
        let gib = |v: u64| v as f64 / f64::from(1u32 << 30);
        (self.budget < full.memory).then(|| {
            format!(
                "this app uses {:.1} GiB and other programs and the system {:.1} GiB of this computer's \
                 {:.1} GiB: the tasks may use {:.2} GiB now, not {:.2} GiB, and new tasks wait for memory",
                gib(self.own),
                gib(self.others),
                gib(self.total),
                gib(self.budget),
                gib(full.memory)
            )
        })
    }
}

/// A process of ours whose memory admission looks at (pxc-dncb): what it holds now and what of it
/// our accounting stands for (a runner: a fresh runner's floor and its attempt's reservation; a
/// holder in another process: its reservations). A reservation stands for what a running task may
/// still use, not for the heap a runner keeps from its earlier tasks (the warm device runner's): what
/// it holds beyond is used, as other programs' memory is, and new grants get less by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holding {
    pub resident: u64,
    pub covered: u64,
}

impl Holding {
    /// What admission counts as ours of it ([`LiveMemory::of`]): at most what is covered.
    pub fn ours(&self) -> u64 {
        self.resident.min(self.covered)
    }

    /// What it holds beyond what is covered.
    pub fn beyond(&self) -> u64 {
        self.resident.saturating_sub(self.covered)
    }
}

/// The room kept above what other programs use now, for their growth until the next look: a
/// thirty-second of the machine, at least 1 GiB.
pub fn headroom(total: u64) -> u64 {
    (total / 32).max(1 << 30)
}

/// The node setting of the memory budget in bytes: the one this process was given
/// ([`set_memory_setting`]), else the variable; `None` when it is not set, empty, or `auto`.
pub fn memory_setting() -> Result<Option<u64>, String> {
    if let Some(bytes) = *GIVEN_MEMORY.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Ok(Some(bytes));
    }
    std::env::var(MEMORY_SETTING_VARIABLE).map_or(Ok(None), |text| parse_memory_setting(&text))
}

/// A process: its id and its start time, which tells it from a later process with the same id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessIdentity {
    pub pid: u32,
    /// The start time (Linux: clock ticks after boot, field 22 of `/proc/<pid>/stat`; macOS,
    /// Windows, FreeBSD: seconds since the epoch, as the system reports it); 0 where the system
    /// does not show it.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub start: u64,
}

/// The start time of the process `pid`; `Ok(None)` when no process has that id, an error when
/// the system cannot show it.
#[cfg(target_os = "linux")]
fn start_time(pid: u32) -> io::Result<Option<u64>> {
    let stat = match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat,
        // A process that has ended but is not yet reaped still has its stat: its start time
        // stays, and its identity is shown alive until its parent waits for it.
        Err(e) if e.kind() == io::ErrorKind::NotFound && Path::new("/proc/self/stat").exists() => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    // The name (field 2) is in parentheses and may hold spaces: count after the last `)`.
    let rest = stat.rsplit_once(')').map(|(_, r)| r).unwrap_or_default();
    rest.split_whitespace().nth(19).and_then(|s| s.parse().ok()).map(Some).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("/proc/{pid}/stat has no start time"))
    })
}

/// The start times of the processes `pids` where there is no `/proc`: one query of the
/// system's process table for all of them (macOS `proc_pidinfo`, Windows `GetProcessTimes`,
/// FreeBSD `kinfo_proc`, through `sysinfo`). On Windows each query takes a snapshot of every
/// process on the system, so a query per process made each locked step cost one snapshot per
/// reservation (pxc-mdif).
#[cfg(not(target_os = "linux"))]
fn start_times(pids: &[u32]) -> Vec<io::Result<Option<u64>>> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    let unknown = |pid: u32| io::Error::other(format!("the system does not show the start of process {pid}"));
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return pids.iter().map(|&pid| Err(unknown(pid))).collect();
    }
    if pids.is_empty() {
        return Vec::new();
    }
    let ids: Vec<Pid> = pids.iter().map(|&pid| Pid::from_u32(pid)).collect();
    let mut system = System::new();
    system.refresh_processes_specifics(ProcessesToUpdate::Some(&ids), true, ProcessRefreshKind::nothing());
    pids.iter()
        .zip(&ids)
        .map(|(&pid, id)| match system.process(*id).map(sysinfo::Process::start_time) {
            Some(0) => Err(unknown(pid)),
            Some(start) => Ok(Some(start)),
            None => gone(pid).then_some(None).ok_or_else(|| unknown(pid)),
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn start_times(pids: &[u32]) -> Vec<io::Result<Option<u64>>> {
    pids.iter().map(|&pid| start_time(pid)).collect()
}

#[cfg(not(target_os = "linux"))]
fn start_time(pid: u32) -> io::Result<Option<u64>> {
    start_times(&[pid]).pop().unwrap_or_else(|| Err(io::Error::other("no answer")))
}

/// Whether no process has the id `pid`, where the process table did not show it: a process of
/// another user, or one the table cannot read, is not taken for an ended one (unix: `kill` with
/// no signal; Windows lists every process).
#[cfg(all(unix, not(target_os = "linux")))]
fn gone(pid: u32) -> bool {
    let Ok(pid) = i32::try_from(pid) else { return false };
    rustix::process::Pid::from_raw(pid)
        .is_some_and(|pid| rustix::process::test_kill_process(pid) == Err(rustix::io::Errno::SRCH))
}

#[cfg(not(unix))]
fn gone(_pid: u32) -> bool {
    true
}

impl ProcessIdentity {
    /// The identity of the process `pid` now.
    pub fn of(pid: u32) -> Self {
        Self { pid, start: start_time(pid).ok().flatten().unwrap_or(0) }
    }

    /// This process (read once: its identity does not change).
    pub fn current() -> Self {
        static CURRENT: OnceLock<ProcessIdentity> = OnceLock::new();
        *CURRENT.get_or_init(|| Self::of(std::process::id()))
    }

    /// `Some(false)` when the end of this process is shown (no process with its id, or one
    /// with another start time), `Some(true)` when it runs, `None` when the system cannot show
    /// it (the reservation then stays).
    pub fn alive(&self) -> Option<bool> {
        if self.start == 0 {
            return None;
        }
        self.verdict(start_time(self.pid))
    }

    /// [`Self::alive`] from the start time the system gave for this id.
    fn verdict(&self, start: io::Result<Option<u64>>) -> Option<bool> {
        match start {
            Ok(Some(start)) => Some(start == self.start),
            Ok(None) => Some(false),
            Err(_) => None,
        }
    }
}

/// The processes that this process vouches for: its runners while it holds them ([`Vouch`]).
static VOUCHED: Mutex<Vec<ProcessIdentity>> = Mutex::new(Vec::new());

/// While it lives, the locked steps of this process take its process for a live one without
/// asking the system: a runner of this worker, whose end the worker sees itself (its output
/// closes) and after which it releases the runner's reservation. This process itself is always
/// taken for live. Other holders are asked of the system, all in one query.
#[derive(Debug)]
pub struct Vouch(ProcessIdentity);

impl Vouch {
    pub fn new(identity: ProcessIdentity) -> Self {
        if let Ok(mut v) = VOUCHED.lock() {
            v.push(identity);
        }
        Self(identity)
    }

    pub fn identity(&self) -> ProcessIdentity {
        self.0
    }
}

impl Drop for Vouch {
    fn drop(&mut self) {
        if let Ok(mut v) = VOUCHED.lock()
            && let Some(at) = v.iter().position(|i| *i == self.0)
        {
            v.swap_remove(at);
        }
    }
}

/// The process ids of the runners this process holds now (the machine sampler follows them).
pub fn vouched_pids() -> Vec<u32> {
    VOUCHED.lock().map(|v| v.iter().map(|i| i.pid).collect()).unwrap_or_default()
}

/// The holders among `reservations` whose end is shown: this process and those it vouches for
/// are live; the others are asked of the system in one query.
fn ended_holders(reservations: &[Reservation]) -> Vec<ProcessIdentity> {
    let me = ProcessIdentity::current();
    let vouched = VOUCHED.lock().map(|v| v.clone()).unwrap_or_default();
    let mut ask: Vec<ProcessIdentity> = reservations
        .iter()
        .map(|r| r.holder)
        .filter(|h| h.start != 0 && *h != me && !vouched.contains(h))
        .collect();
    ask.sort_unstable();
    ask.dedup();
    let pids: Vec<u32> = ask.iter().map(|h| h.pid).collect();
    ask.into_iter()
        .zip(start_times(&pids))
        .filter_map(|(h, start)| (h.verdict(start) == Some(false)).then_some(h))
        .collect()
}

/// One reservation of the workstation record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reservation {
    /// The attempt that holds it, unique on the workstation (`<project>#j<job>-a<attempt>`).
    pub key: String,
    /// The runner that holds it.
    pub holder: ProcessIdentity,
    pub resources: Resources,
    /// The GPU slot of a GPU attempt (its device line); `None`: no GPU, or a node whose one GPU
    /// the budget alone describes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordFile {
    #[serde(default)]
    reservations: Vec<Reservation>,
}

/// The last line of a whole record.
const RECORD_END: &str = "# end\n";

/// The reservations of the record text. A text that does not parse and is not whole (zeros, or
/// no last line) was torn by a system stop: the record is replaced by a rename, so a process
/// stop leaves the old one or the new one. No holder lived on after that stop: it is empty.
fn parse_record(text: &[u8]) -> io::Result<Vec<Reservation>> {
    let invalid = |e: String| io::Error::new(io::ErrorKind::InvalidData, e);
    let parsed = std::str::from_utf8(text)
        .map_err(|e| invalid(e.to_string()))
        .and_then(|t| toml::from_str::<RecordFile>(t).map_err(|e| invalid(e.to_string())));
    match parsed {
        Ok(record) => Ok(record.reservations),
        Err(_) if text.contains(&0) || !text.ends_with(RECORD_END.as_bytes()) => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

/// The workstation record of reservations.
#[derive(Clone, Debug)]
pub struct Workstation {
    path: PathBuf,
}

impl Workstation {
    pub fn new(path: &Path) -> Self {
        Self { path: path.to_path_buf() }
    }

    /// One step under the operating-system lock of the record: reads the reservations, drops
    /// those whose holder has ended, gives them to `f`, and writes them back when `f` changed
    /// them (a new file, renamed over the record). `flush`: the step returns when the new record
    /// is durable; a step that only ends reservations needs none.
    fn locked<T>(&self, flush: bool, f: impl FnOnce(&mut Vec<Reservation>) -> T) -> io::Result<T> {
        let folder = self.path.parent().ok_or_else(|| io::Error::other("the record has no folder"))?;
        std::fs::create_dir_all(folder)?;
        let lock =
            std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(self.lock_path())?;
        let since = Instant::now();
        while !craft_atomic_publish::try_lock_exclusive(&lock)? {
            if since.elapsed() > LOCK_WAIT {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "the workstation record stays locked"));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut text = Vec::new();
        match std::fs::File::open(&self.path) {
            Ok(mut file) => {
                file.read_to_end(&mut text)?;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let before = parse_record(&text)?;
        let ended = ended_holders(&before);
        let mut list: Vec<Reservation> =
            before.iter().filter(|r| !ended.contains(&r.holder)).cloned().collect();
        let out = f(&mut list);
        if list != before {
            let text = toml::to_string(&RecordFile { reservations: list })
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let temp = self.path.with_extension(format!("tmp-{}", std::process::id()));
            let mut file = std::fs::File::create(&temp)?;
            file.write_all(text.as_bytes())?;
            file.write_all(RECORD_END.as_bytes())?;
            if flush {
                craft_atomic_publish::sync(&file)?;
            }
            drop(file);
            std::fs::rename(&temp, &self.path)?;
            if flush {
                // A folder handle that every system opens (std opens no folder on Windows).
                craft_atomic_publish::sync_dir(cap_std::fs::Dir::open_ambient_dir(
                    folder,
                    cap_std::ambient_authority(),
                )?)?;
            }
        }
        drop(lock);
        Ok(out)
    }

    fn lock_path(&self) -> PathBuf {
        self.path.with_extension("lock")
    }

    /// The live reservations.
    pub fn reservations(&self) -> io::Result<Vec<Reservation>> {
        self.locked(false, |list| list.clone())
    }

    /// The check of the free resources and the new reservations, in one locked step, durable
    /// when it returns: each in its order, on what those before it leave free. Gives for each
    /// that does not fit the shortfall (the resource, the amount asked for, the amount free).
    pub fn reserve(
        &self,
        budget: &Resources,
        reservations: Vec<Reservation>,
    ) -> io::Result<Vec<Option<String>>> {
        self.reserve_within(|_| *budget, &[], reservations)
    }

    /// [`Workstation::reserve`] within the budget that `budget_of` gives for the live
    /// reservations (the machine's memory now beside their holders: [`LiveMemory`]), and with
    /// several GPU slots (`gpus`), the GPU side of each reservation within its slot beside the
    /// reservations of every process on that device.
    pub fn reserve_within(
        &self,
        budget_of: impl FnOnce(&[Reservation]) -> Resources,
        gpus: &[GpuSlot],
        reservations: Vec<Reservation>,
    ) -> io::Result<Vec<Option<String>>> {
        self.locked(true, |list| {
            let budget = budget_of(list);
            let mut used = list.iter().fold(Resources::default(), |sum, r| sum.plus(&r.resources));
            let mut free = devices_free(gpus, list.iter().map(|r| (&r.resources, r.device.as_deref())));
            reservations
                .into_iter()
                .map(|reservation| {
                    let short = reservation.resources.shortfall(&budget.minus(&used)).or_else(|| {
                        device_shortfall(&free, &reservation.resources, reservation.device.as_deref())
                    });
                    if short.is_none() {
                        if let Some((_, left)) =
                            free.iter_mut().find(|(n, _)| Some(n.as_str()) == reservation.device.as_deref())
                        {
                            *left = left.minus(&gpu_side(&reservation.resources));
                        }
                        used = used.plus(&reservation.resources);
                        list.retain(|r| r.key != reservation.key);
                        list.push(reservation);
                    }
                    short
                })
                .collect()
        })
    }

    /// Ends reservations (after the end of their runners is shown).
    pub fn release(&self, keys: &[String]) -> io::Result<()> {
        self.locked(false, |list| list.retain(|r| !keys.contains(&r.key)))
    }
}

/// The nearest folder of `path` that exists (a project or an export folder that a run makes
/// is counted on the file system of its parent).
fn existing(path: &Path) -> Option<&Path> {
    path.ancestors().find(|p| p.exists())
}

/// The free bytes of the file system of `path` for this user, where the system tells
/// (`statvfs`); `None` elsewhere.
#[cfg(unix)]
pub fn free_space(path: &Path) -> Option<u64> {
    let s = rustix::fs::statvfs(existing(path)?).ok()?;
    s.f_bavail.checked_mul(s.f_frsize)
}

/// The free bytes of the file system of `path`: not known on this system.
#[cfg(not(unix))]
pub fn free_space(_path: &Path) -> Option<u64> {
    None
}

/// The identity of the file system of `path` (its device number), so that roots on one file
/// system are counted together; `None` where it is not known.
#[cfg(unix)]
pub fn file_system_of(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(existing(path)?).ok().map(|m| m.dev())
}

/// The identity of the file system of `path` on Windows: its drive or share (the prefix of its
/// full path, case folded), from its nearest existing folder. A folder mounted into a drive
/// counts with the drive.
#[cfg(windows)]
pub fn file_system_of(path: &Path) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    use std::path::Component;
    let full = std::fs::canonicalize(existing(path)?).ok()?;
    let Some(Component::Prefix(prefix)) = full.components().next() else { return None };
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    prefix.as_os_str().to_string_lossy().to_lowercase().hash(&mut hasher);
    Some(hasher.finish())
}

/// The identity of the file system of `path`: not known on this system.
#[cfg(not(any(unix, windows)))]
pub fn file_system_of(_path: &Path) -> Option<u64> {
    None
}

/// Whether the file system of `path` is local or a network one, with its type where known
/// (`local`, `network (nfs)`, ...; plans/fv/jobs.md §4.12 `doctor`): from the file system
/// magic of `statfs` on Linux; `None` elsewhere.
#[cfg(target_os = "linux")]
pub fn file_system_kind(path: &Path) -> Option<String> {
    let magic = rustix::fs::statfs(existing(path)?).ok()?.f_type as u64;
    let network = match magic {
        0x6969 => "nfs",
        0x517b => "smb",
        0xff53_4d42 => "cifs",
        0xfe53_4d42 => "smb2",
        0x0102_1997 => "9p",
        0x00c3_6400 => "ceph",
        0x0bd0_0bd0 => "lustre",
        0x6573_5546 => "fuse (sshfs and others; may be remote)",
        0x7461_636f => "ocfs2",
        0x4750_4653 => "gpfs",
        0x0047_4653 => "gfs2",
        0x5346_414f => "afs",
        _ => return Some("local".into()),
    };
    Some(format!("network ({network})"))
}

/// Whether the file system of `path` is local or a network one: not known on this system.
#[cfg(not(target_os = "linux"))]
pub fn file_system_kind(_path: &Path) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The environment variable that makes [`holder_child`] a process that waits.
    const CHILD: &str = "PXC_TEST_RESERVATION_HOLDER";

    /// The node's memory setting: GiB with a fraction, `auto` or empty for the default, and a
    /// typo refused with the setting's name (never taken for the default, which would run a
    /// 16 GB workstation's job at this machine's sizes).
    #[test]
    fn memory_setting_is_gib_or_auto_and_a_typo_is_refused() {
        assert_eq!(parse_memory_setting("12"), Ok(Some(12 << 30)));
        assert_eq!(parse_memory_setting(" 0.5 "), Ok(Some(1 << 29)));
        assert_eq!(parse_memory_setting("auto"), Ok(None));
        assert_eq!(parse_memory_setting(""), Ok(None));
        for bad in ["12G", "0", "-4", "NaN", "inf"] {
            let e = parse_memory_setting(bad).unwrap_err();
            assert!(e.contains(MEMORY_SETTING_VARIABLE), "{bad}: {e}");
        }
        // The CPU slots setting alike: a count, `auto` or empty, a typo refused.
        assert_eq!(parse_slots_setting(" 8 "), Ok(Some(8)));
        assert_eq!(parse_slots_setting("auto"), Ok(None));
        for bad in ["0", "-1", "8.5", "eight"] {
            let e = parse_slots_setting(bad).unwrap_err();
            assert!(e.contains(SLOTS_SETTING_VARIABLE), "{bad}: {e}");
        }
    }

    /// The room for the system follows the machine (pxc-divi): the smallest workstation keeps its
    /// 12 GiB (D14.8; phone-28 runs at 12 GiB), a large one is not cut by a flat quarter; what
    /// other programs use now lowers the budget of admission, never below the floor's room, and
    /// our own holders' memory is not counted against us.
    #[test]
    fn the_memory_budget_follows_the_machine_and_what_others_use() {
        let gib = |g: u64| g << 30;
        assert_eq!(gib(16) - system_floor(gib(16)), gib(12), "the smallest workstation");
        assert_eq!(gib(64) - system_floor(gib(64)), gib(57));
        assert!(gib(184) - system_floor(gib(184)) > gib(169), "was 138 GiB by a flat quarter");
        assert_eq!(gib(8) - system_floor(gib(8)), gib(6));
        let full = Resources::cpu(32, gib(184) - system_floor(gib(184)), 0);
        // A quiet machine: others use 6 GiB, the floor's room holds.
        let quiet = LiveMemory::of(MachineMemory { total: gib(184), available: gib(178) }, 0, 0);
        assert_eq!(quiet.limit(&full), full);
        assert_eq!(quiet.note(&full), None);
        // Another program takes 60 GiB: the budget of admission falls by it and the headroom.
        let busy = LiveMemory::of(MachineMemory { total: gib(184), available: gib(118) }, 0, 0);
        assert_eq!(busy.others, gib(66));
        assert_eq!(busy.limit(&full).memory, gib(184) - gib(66) - headroom(gib(184)));
        assert!(busy.note(&full).is_some_and(|n| n.contains("66.0 GiB") && n.contains("wait")));
        // Our runners hold 50 GiB of the used memory: theirs, not the others'.
        let ours = LiveMemory::of(MachineMemory { total: gib(184), available: gib(118) }, gib(50), 0);
        assert_eq!(ours.others, gib(16));
        // The smallest workstation with a desktop of 3 GiB still gets its 12 GiB.
        let small = LiveMemory::of(MachineMemory { total: gib(16), available: gib(13) }, 0, 0);
        assert_eq!(small.budget, gib(12));
    }

    /// The stall of pxc-7x6w: on an 8 GiB node (a container) the coordinator held 1.8 GiB and
    /// nothing else ran beside the tasks; a whole headroom on top of it left 5.2 of the 6 GiB
    /// budget, below the tiles planned for 6, and they waited for ever. This process is what the
    /// floor is kept for: the headroom is for other programs, at most as much as they use.
    #[test]
    fn this_process_alone_leaves_the_tasks_their_budget() {
        let mib = |m: u64| m << 20;
        let total = mib(8192);
        let full = Resources::cpu(16, total - system_floor(total), 0);
        let node = |own: u64, others: u64| {
            LiveMemory::of(MachineMemory { total, available: total - mib(own) - mib(others) }, 0, mib(own))
        };
        let alone = node(1843, 0);
        assert_eq!(alone.limit(&full), full, "the coordinator within the floor: the whole budget");
        assert_eq!(alone.note(&full), None);
        // Past the floor it is used memory like any other: the tasks get what is left, no less.
        assert_eq!(node(2560, 0).budget, total - mib(2560));
        // Other programs keep room for their growth: as much as they use, at most the headroom.
        assert_eq!(node(1024, 512).budget, full.memory);
        assert_eq!(node(1843, 512).budget, total - mib(1843 + 512 + 512));
        let desktop = node(1843, 1536);
        assert_eq!(desktop.budget, total - mib(1843 + 1536) - headroom(total));
        // The note tells this app's memory from the others'.
        let note = desktop.note(&full).unwrap_or_default();
        assert!(note.contains("this app uses 1.8 GiB") && note.contains("system 1.5 GiB"), "{note}");
    }

    /// The kill of pxc-dncb: on a 16 GiB node a warm runner held twice its task's reservation (the
    /// heap of its earlier tasks), counted as ours, and the node granted declarations beside it. A
    /// runner's memory beyond what its reservation covers is used: the budget falls by it. A runner
    /// at its reservation loses the node nothing.
    #[test]
    fn a_runner_beyond_its_reservation_lowers_the_budget() {
        let gib = |g: u64| g << 30;
        // The system and the coordinator use 3 GiB; the runner's reservation and floor are 6 GiB.
        let budget = |resident: u64| {
            let runner = Holding { resident, covered: gib(6) };
            let now = MachineMemory { total: gib(16), available: gib(16) - gib(3) - resident };
            LiveMemory::of(now, runner.ours(), 0).budget
        };
        assert_eq!(budget(gib(6)), gib(12), "at its reservation: the whole budget of the node");
        assert_eq!(budget(gib(5)), gib(12), "under it: its reservation counts, not its memory");
        assert_eq!(budget(gib(9)), gib(9), "3 GiB beyond it: the budget falls by them");
    }

    /// The holder of `ended_holder_is_dropped`: this test binary started again with this test
    /// only, which waits while the variable is set (so it does the same on every system). Run
    /// alone, it ends at once.
    #[test]
    fn holder_child() {
        if std::env::var_os(CHILD).is_some() {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    /// The bug of pxc-oy6p: a reservation whose holder was killed stayed in the record for
    /// good where there is no /proc, and later runs waited for it with no end. On every system
    /// of the native check, a live holder is shown alive, a killed one ended, and a locked step
    /// drops its reservation and keeps the live one; an identity with another start time (the
    /// id taken again by a later process) is ended too.
    #[test]
    fn ended_holder_is_dropped() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "admission::tests::holder_child", "--test-threads=1"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let holder = ProcessIdentity::of(child.id());
        let me = ProcessIdentity::current();
        assert_ne!(me.start, 0, "this system shows the start of a process");
        assert_eq!(me.alive(), Some(true));
        assert_eq!(holder.alive(), Some(true), "{holder:?}");
        assert_eq!(ProcessIdentity { start: me.start + 1, ..me }.alive(), Some(false), "a later process");

        let tmp = tempfile::tempdir().unwrap();
        let ws = Workstation::new(&tmp.path().join("workstation/reservations.toml"));
        let held = |key: &str, holder| Reservation {
            key: key.into(),
            holder,
            resources: Resources::cpu(1, 1 << 30, 0),
            device: None,
        };
        ws.reserve(&Resources::UNLIMITED, vec![held("killed", holder), held("live", me)]).unwrap();
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(holder.alive(), Some(false), "{holder:?}");
        let keys: Vec<String> = ws.reservations().unwrap().into_iter().map(|r| r.key).collect();
        assert_eq!(keys, ["live"], "the killed holder's reservation is dropped");
    }

    /// A vouched holder is not asked of the system while its [`Vouch`] lives, and is asked
    /// again after: a vouch that outlived its runner would keep that runner's reservation in the
    /// record for good (pxc-mdif).
    #[test]
    fn vouch_ends_with_its_runner() {
        let me = ProcessIdentity::current();
        // An identity whose process the system shows ended (another start time on this id).
        let ended = ProcessIdentity { start: me.start + 7, ..me };
        let tmp = tempfile::tempdir().unwrap();
        let ws = Workstation::new(&tmp.path().join("workstation/reservations.toml"));
        let vouch = Vouch::new(ended);
        let r = Reservation {
            key: "runner".into(),
            holder: ended,
            resources: Resources::cpu(1, 1 << 30, 0),
            device: None,
        };
        ws.reserve(&Resources::UNLIMITED, vec![r]).unwrap();
        assert_eq!(ws.reservations().unwrap().len(), 1, "vouched: kept");
        drop(vouch);
        assert!(ws.reservations().unwrap().is_empty(), "the vouch ended: the system is asked");
    }

    /// Two GPU slots (plans/fv/jobs.md §4.7 "GPU slots"; row M4-10): each takes GPU tasks up to
    /// its own places and GPU memory, beside the reservations that another process holds on it,
    /// while the other slot still takes its own. Catches one node-wide GPU sum (a 10 GiB task
    /// admitted onto an 8 GiB GPU because the two GPUs hold 16 together) and a slot that does not
    /// see another process's tasks on its device.
    #[test]
    fn each_gpu_slot_admits_within_its_own_budget() {
        let gib = |g: u64| g << 30;
        let slot = |name: &str, memory| GpuSlot { name: name.into(), setting: name.into(), memory };
        let gpus = vec![slot("A", gib(8)), slot("B", gib(12))];
        let node = Admission::defaults(32).with_gpus(gpus.clone()).budget;
        assert_eq!((node.gpu, node.gpu_memory, node.gpu_memory_of_one()), (16, gib(20), gib(12)));
        let task = |g: u64| Resources::cpu(1, gib(1), 0).with_gpu(Resources::GPU_TASK_PLACES, gib(g));
        assert!(!task(13).fits(&node), "larger than the largest GPU: fits no slot");
        assert!(task(12).fits(&node));

        let tmp = tempfile::tempdir().unwrap();
        let ws = Workstation::new(&tmp.path().join("workstation/reservations.toml"));
        let me = ProcessIdentity::current();
        let on = |key: &str, g: u64, device: &str| Reservation {
            key: key.into(),
            holder: me,
            resources: task(g),
            device: Some(device.into()),
        };
        // Another process holds 6 GiB of A.
        ws.reserve(&node, vec![on("other", 6, "A")]).unwrap();
        let short = ws.reserve_within(|_| node, &gpus, vec![on("a1", 3, "A"), on("b1", 10, "B")]).unwrap();
        assert!(short[0].as_deref().is_some_and(|s| s.contains("on A")), "{short:?}");
        assert_eq!(short[1], None, "B is free: its own budget");
        let short = ws.reserve_within(|_| node, &gpus, vec![on("a2", 2, "A"), on("b2", 3, "B")]).unwrap();
        assert_eq!(short[0], None, "2 GiB fit beside the other process's 6 on A");
        assert!(short[1].is_some(), "B holds 10 of its 12 GiB: {short:?}");
        let free = devices_free(
            &gpus,
            ws.reservations().unwrap().iter().map(|r| (&r.resources, r.device.as_deref())),
        )
        .into_iter()
        .map(|(_, r)| (r.gpu, r.gpu_memory))
        .collect::<Vec<_>>();
        assert_eq!(free, [(4, 0), (6, gib(2))]);
    }

    /// A record torn by a system stop (cut, or zeros where its bytes were) would stop every
    /// later run of the workstation; it counts as empty. A whole record that does not parse
    /// stays an error: it may hold live reservations.
    #[test]
    fn a_torn_record_is_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("reservations.toml");
        let ws = Workstation::new(&path);
        let holder = ProcessIdentity::current();
        let r =
            Reservation { key: "a".into(), holder, resources: Resources::cpu(1, 1 << 30, 0), device: None };
        ws.reserve(&Resources::UNLIMITED, vec![r]).unwrap();
        let whole = std::fs::read(&path).unwrap();
        for torn in [whole[..whole.len() / 2].to_vec(), vec![0; whole.len()]] {
            std::fs::write(&path, &torn).unwrap();
            assert!(ws.reservations().unwrap().is_empty());
        }
        std::fs::write(&path, format!("reservations = 3\n{RECORD_END}")).unwrap();
        assert!(ws.reservations().is_err());
    }
}
