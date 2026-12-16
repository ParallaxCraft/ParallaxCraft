//! The memory watch of the runners (plans/fv/jobs.md §4.6 "Runner stops", §4.7 "Admission on the
//! worker"): a task's reservation holds its peak working set, and a runner that uses more than
//! its reservation is ended when the overruns no longer fit what the node's budget leaves free.
//! Its attempt ends task-sized with the memory it used, so the next attempt reserves more
//! (`parallaxcraft_jobs::JobState::resources_of_attempt`); it is never a node-side retry at the
//! same size. A runner the system ended (its out-of-memory killer) while it was over its
//! reservation ends the same way.
//!
//! A task's own memory is the runner's resident memory less what it held when the task started
//! (a warm runner keeps its device and code; an idle runner holds no reservation). While the node
//! has room, an overrun is let run: a declaration is an estimate, and ending a task that the
//! machine can hold costs its work for nothing. At a lowered budget the same overrun is ended, so
//! a run at a small budget behaves as the small machine would (pxc-76jb).
//!
//! A runner also keeps memory after a task: the allocator keeps what the task freed for reuse,
//! and a kind may keep a cache for its next task (C5's decoded maps). That memory is in no
//! reservation, and a task that starts in it has a peak of the kept memory rather than of its own
//! work: on `phone-28` at a 5 GiB node a C8 mesh task of 0.33 GiB peaked at 1.76 GiB (pxc-rrh5).
//! Runs of one kind do not reuse it well (the mesh tasks of one runner grew it to 1.0 GiB). So a
//! CPU attempt goes only to an idle runner that keeps at most [`KEPT_ALLOWANCE`] beyond a fresh
//! runner; a CPU runner that keeps more and gets no attempt is retired, and a fresh runner (a few
//! ms to start) takes the attempt (platform §3.6: kept buffers count against the budget, and an
//! idle runner stops when a task needs the memory). A runner with a device stays warm for the GPU
//! attempts: its device and pipelines are kept on purpose. Where glibc is the allocator, a runner's
//! mmap threshold is fixed (`RUNNER_TUNABLES`, pxc-d3x2): a large block goes back to the system
//! when it is freed, so the warm device runner keeps little of the heap of its GPU attempts, and a
//! task's peak holds little of what it freed earlier in the task.

/// How often the worker looks at the memory of its busy runners while it waits.
pub(crate) const EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// The memory an idle runner may keep beyond a fresh runner's and still take a CPU attempt: a
/// tenth of the smallest C8 blocked task's own peak (mesh, 0.33 GiB on `phone-28` at a 5 GiB
/// node), so the peak measured for such a task stays within a tenth of its own.
pub(crate) const KEPT_ALLOWANCE: u64 = 32 << 20;

/// What the worker knows of the memory of a busy runner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Watch {
    /// The memory its attempt reserved.
    pub(crate) reserved: u64,
    /// Its resident memory when it got the task.
    pub(crate) base: u64,
    /// The task's own memory when last seen (resident less `base`).
    pub(crate) seen: u64,
    /// The task's own memory when the worker ended the runner for memory.
    pub(crate) ended: Option<u64>,
}

impl Watch {
    /// Of a runner whose process ended: the memory its task used, when that end was for memory
    /// (the worker ended it, or the system did while the task was over its reservation).
    pub(crate) fn memory_end(&self, killed_by_system: bool) -> Option<u64> {
        self.ended.or_else(|| (killed_by_system && self.seen > self.reserved).then_some(self.seen))
    }
}

/// The runner to end for memory, by its place in `watches`: the one most over its reservation,
/// when the overruns together pass `room`, what the node's budget leaves free beside the
/// reservations. `None` while they fit.
pub(crate) fn to_end(watches: &[Watch], room: u64) -> Option<usize> {
    let over = |w: &Watch| w.seen.saturating_sub(w.reserved);
    let total = watches.iter().map(over).fold(0u64, u64::saturating_add);
    if total <= room {
        return None;
    }
    (0..watches.len()).filter(|i| over(&watches[*i]) > 0).max_by_key(|i| over(&watches[*i]))
}

/// The resident memory of the process `pid` (Linux: `VmRSS` of `/proc/<pid>/status`).
#[cfg(target_os = "linux")]
pub(crate) fn resident(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kib: u64 = line.trim_start_matches("VmRSS:").trim().trim_end_matches("kB").trim().parse().ok()?;
    kib.checked_mul(1024)
}

/// The resident memory of the process `pid` (macOS, Windows, FreeBSD: through `sysinfo`).
#[cfg(not(target_os = "linux"))]
pub(crate) fn resident(pid: u32) -> Option<u64> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return None;
    }
    let pid = Pid::from_u32(pid);
    let mut system = System::new();
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        false,
        ProcessRefreshKind::nothing().with_memory(),
    );
    system.process(pid).map(sysinfo::Process::memory)
}

/// The resident memory of each process of `pids`, in their order (`None`: not known): one query
/// of the system where there is no `/proc` (a query per process takes a snapshot of every process
/// on Windows, pxc-mdif).
#[cfg(target_os = "linux")]
pub(crate) fn resident_each(pids: &[u32]) -> Vec<Option<u64>> {
    pids.iter().map(|&pid| resident(pid)).collect()
}

/// The resident memory of each process of `pids` (macOS, Windows, FreeBSD: one `sysinfo` query).
#[cfg(not(target_os = "linux"))]
pub(crate) fn resident_each(pids: &[u32]) -> Vec<Option<u64>> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    if !sysinfo::IS_SUPPORTED_SYSTEM || pids.is_empty() {
        return vec![None; pids.len()];
    }
    let ids: Vec<Pid> = pids.iter().map(|&pid| Pid::from_u32(pid)).collect();
    let mut system = System::new();
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&ids),
        false,
        ProcessRefreshKind::nothing().with_memory(),
    );
    ids.iter().map(|id| system.process(*id).map(sysinfo::Process::memory)).collect()
}

/// Whether a runner process was ended by a kill that no one could catch (`SIGKILL`: the
/// system's out-of-memory killer sends it). Elsewhere no end tells it.
#[cfg(unix)]
pub(crate) fn killed(status: Option<std::process::ExitStatus>) -> bool {
    use std::os::unix::process::ExitStatusExt;
    status.and_then(|s| s.signal()) == Some(9)
}

#[cfg(not(unix))]
pub(crate) fn killed(_status: Option<std::process::ExitStatus>) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watch(reserved: u64, seen: u64) -> Watch {
        Watch { reserved, seen, ..Watch::default() }
    }

    /// Overruns are let run while the node's free budget holds them; past it the runner most
    /// over its reservation ends, not the largest one within its own (catches ending a task
    /// that kept to its reservation, or ending tasks the node could hold).
    #[test]
    fn the_runner_most_over_its_reservation_ends_when_the_room_is_gone() {
        let list = [watch(4 << 30, 6 << 30), watch(1 << 30, 2 << 30), watch(8 << 30, 7 << 30)];
        assert_eq!(to_end(&list, 3 << 30), None, "3 GiB over, 3 GiB free");
        assert_eq!(to_end(&list, (3 << 30) - 1), Some(0));
        assert_eq!(to_end(&[watch(8 << 30, 7 << 30)], 0), None, "within its reservation");
    }

    /// A runner the system killed counts as a memory end only when its task was over its
    /// reservation; one the worker ended keeps the amount it saw then.
    #[test]
    fn a_kill_is_a_memory_end_only_over_the_reservation() {
        assert_eq!(watch(1 << 30, 2 << 30).memory_end(true), Some(2 << 30));
        assert_eq!(watch(1 << 30, 2 << 30).memory_end(false), None);
        assert_eq!(watch(4 << 30, 2 << 30).memory_end(true), None);
        let ended = Watch { ended: Some(5 << 30), ..watch(1 << 30, 2 << 30) };
        assert_eq!(ended.memory_end(false), Some(5 << 30));
    }
}
