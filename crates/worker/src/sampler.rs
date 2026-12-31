//! The machine sampler of a traced run (pxc-srrt; plans/fv/platform.md §3.10 rule 7): while it
//! lives, a thread samples the machine and the processes of the run (this process and the runners
//! it holds) and writes each sample as counters of the run's trace, so a stage's busy cores, its
//! memory and its disk traffic can be read beside its spans on every platform. A report only: no
//! decision reads it, and with no trace installed the samples go nowhere.
//!
//! Each sample (every [`EVERY`]):
//! - `machine`: busy cores of the whole machine and of the run's processes (their CPU time over
//!   the interval), the run's resident memory and the machine's available memory (GiB), the
//!   run's runner count, the run's disk reads and writes (MB/s; on Windows all its I/O), and on
//!   Linux the cores waiting on I/O (`iowait` of `/proc/stat`);
//! - `coord.io`: the file work of this process so far (`parallaxcraft_store::io_counts`: the
//!   coordinator's records and publications; cumulative counts and seconds);
//! - every [`CORE_EVERY`]: `core NN`, the busy share of each logical core (where the system
//!   places the work: performance or efficiency cores).
//!
//! At its start a `machine` mark gives the processor, its logical and physical cores, each
//! core's frequency (MHz; on a hybrid processor the performance cores run faster) and the memory.

use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use sysinfo::{CpuRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, RefreshKind, System};

/// How often the machine is sampled.
pub const EVERY: Duration = Duration::from_millis(500);

/// How often each core's busy share is sampled.
pub const CORE_EVERY: Duration = Duration::from_secs(2);

const GIB: f64 = (1u64 << 30) as f64;

/// The sampling thread; it stops and is joined when this drops.
#[derive(Debug)]
pub struct Sampler {
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Sampler {
    /// Starts sampling into the trace of this process (see the module text).
    pub fn start() -> Self {
        let (stop, stopped) = channel();
        let thread =
            std::thread::Builder::new().name("machine sampler".into()).spawn(move || run(&stopped)).ok();
        Self { stop: Some(stop), thread }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // A closed channel ends the wait at once.
        drop(self.stop.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The CPU time of the run's processes when last seen, by process id.
type Seen = BTreeMap<u32, u64>;

fn run(stopped: &Receiver<()>) {
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return;
    }
    let mut system =
        System::new_with_specifics(RefreshKind::nothing().with_cpu(CpuRefreshKind::everything()));
    system.refresh_memory();
    let cores = system.cpus().len();
    let mhz: Vec<String> = system.cpus().iter().map(|c| c.frequency().to_string()).collect();
    tracing::info!(
        mark = "machine",
        brand = system.cpus().first().map_or("", sysinfo::Cpu::brand),
        logical_cores = cores,
        physical_cores = System::physical_core_count(),
        core_mhz = mhz.join(" ").as_str(),
        memory_gib = system.total_memory() as f64 / GIB,
    );
    let me = std::process::id();
    let mut seen = Seen::new();
    let mut iowait = IoWait::default();
    let (mut last, mut last_cores) = (Instant::now(), Instant::now());
    loop {
        match stopped.recv_timeout(EVERY) {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(()) | Err(RecvTimeoutError::Disconnected) => return,
        }
        let now = Instant::now();
        let seconds = now.duration_since(last).as_secs_f64().max(1e-3);
        last = now;
        system.refresh_cpu_usage();
        system.refresh_memory();
        let busy_cores = system.cpus().iter().map(|c| f64::from(c.cpu_usage())).sum::<f64>() / 100.0;
        let mut pids: Vec<u32> = crate::admission::vouched_pids();
        pids.push(me);
        let ours = processes(&mut system, &pids, &mut seen, seconds);
        let io = parallaxcraft_store::io_counts::now();
        tracing::info!(
            counter = "machine",
            busy_cores,
            ours_cores = ours.cores,
            ours_resident_gib = ours.resident as f64 / GIB,
            available_gib = system.available_memory() as f64 / GIB,
            runners = pids.len() - 1,
            ours_read_mb_s = ours.read as f64 / 1e6 / seconds,
            ours_write_mb_s = ours.written as f64 / 1e6 / seconds,
            iowait_cores = iowait.cores(cores),
        );
        tracing::info!(
            counter = "coord.io",
            files_created = io.created.n,
            syncs = io.syncs().n,
            sync_s = io.syncs().us as f64 / 1e6,
            publishes = io.native.publishes.n,
            io_s = io.total_us() as f64 / 1e6,
        );
        if now.duration_since(last_cores) >= CORE_EVERY {
            last_cores = now;
            for (i, c) in system.cpus().iter().enumerate() {
                let name = format!("core {i:02}");
                tracing::info!(counter = name.as_str(), busy = f64::from(c.cpu_usage()) / 100.0);
            }
        }
    }
}

/// The run's processes over one interval.
struct Ours {
    /// Busy cores: their CPU time over the interval.
    cores: f64,
    resident: u64,
    read: u64,
    written: u64,
}

fn processes(system: &mut System, pids: &[u32], seen: &mut Seen, seconds: f64) -> Ours {
    let ids: Vec<Pid> = pids.iter().map(|p| Pid::from_u32(*p)).collect();
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&ids),
        true,
        ProcessRefreshKind::nothing().with_cpu().with_memory().with_disk_usage(),
    );
    let mut ours = Ours { cores: 0.0, resident: 0, read: 0, written: 0 };
    let mut cpu_ms = 0u64;
    let mut now = Seen::new();
    for (pid, id) in pids.iter().zip(&ids) {
        let Some(p) = system.process(*id) else { continue };
        let total = p.accumulated_cpu_time();
        // A runner first seen counts its CPU time since its start.
        cpu_ms = cpu_ms.saturating_add(total.saturating_sub(seen.get(pid).copied().unwrap_or(0)));
        now.insert(*pid, total);
        ours.resident = ours.resident.saturating_add(p.memory());
        let disk = p.disk_usage();
        ours.read = ours.read.saturating_add(disk.read_bytes);
        ours.written = ours.written.saturating_add(disk.written_bytes);
    }
    *seen = now;
    ours.cores = cpu_ms as f64 / 1000.0 / seconds;
    ours
}

/// The cores waiting on I/O over the last interval: `iowait` of `/proc/stat` on Linux; `None`
/// elsewhere (no such count).
#[derive(Default)]
struct IoWait {
    /// The iowait and total ticks when last read.
    #[cfg(target_os = "linux")]
    last: Option<(u64, u64)>,
}

impl IoWait {
    #[cfg(target_os = "linux")]
    fn cores(&mut self, cores: usize) -> Option<f64> {
        let stat = std::fs::read_to_string("/proc/stat").ok()?;
        let ticks: Vec<u64> =
            stat.lines().next()?.split_whitespace().skip(1).filter_map(|t| t.parse().ok()).collect();
        let (iowait, total) = (*ticks.get(4)?, ticks.iter().sum::<u64>());
        let before = self.last.replace((iowait, total));
        let (w0, t0) = before?;
        let dt = total.saturating_sub(t0);
        (dt > 0).then(|| iowait.saturating_sub(w0) as f64 / dt as f64 * cores as f64)
    }

    #[cfg(not(target_os = "linux"))]
    fn cores(&mut self, _cores: usize) -> Option<f64> {
        None
    }
}
