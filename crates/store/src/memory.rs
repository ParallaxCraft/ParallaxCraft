//! The read budget of the products: it follows the memory of the machine (plans/fv/platform.md
//! §3.4 "Reader checks"), lowered by the node's memory setting (plans/fv/jobs.md §4.7: the user
//! can lower the budgets of a workstation), so a product that grows with the photo set is refused
//! only where the node cannot hold it.

use std::sync::LazyLock;

use parallaxcraft_artifact::container::ReadBudget;

/// The memory of the smallest workstation (D14.8), assumed where the system does not report
/// its memory.
pub const ASSUMED_MEMORY: u64 = 16 << 30;

/// The budget of one read of a product, or of a part of it, of any size: every reader of data
/// that grows with the photo set takes this one. A fixed budget is for data of a fixed size
/// (a tile, a thumbnail).
pub static READ_BUDGET: LazyLock<ReadBudget> = LazyLock::new(|| {
    let setting =
        std::env::var(MEMORY_SETTING_VARIABLE).ok().and_then(|t| parse_memory_setting(&t).ok().flatten());
    budget_of(physical_memory(), setting)
});

/// Three quarters of the machine's memory: the rest is for the system and for what the reader
/// holds already; at most the node's memory setting (pxc-76jb: a run at a 12 GiB budget reads
/// as a 16 GB machine would). The physical memory, not the free memory, so the same read on the
/// same machine is not refused at one time and done at another.
fn budget_of(physical: Option<u64>, setting: Option<u64>) -> ReadBudget {
    let machine = physical.unwrap_or(ASSUMED_MEMORY) / 4 * 3;
    ReadBudget { bytes: setting.map_or(machine, |s| s.min(machine)) }
}

/// The node setting that lowers the memory budget (plans/fv/jobs.md §4.7: the user can lower the
/// budgets of a worker): GiB, a fraction allowed; empty or `auto`: the default. A runner gets it
/// from its worker, so its reads keep within the same budget.
pub const MEMORY_SETTING_VARIABLE: &str = "PARALLAXCRAFT_MEMORY_GIB";

/// A memory setting in bytes: `None` for empty or `auto`; a positive number of GiB otherwise.
pub fn parse_memory_setting(text: &str) -> Result<Option<u64>, String> {
    let text = text.trim();
    if text.is_empty() || text == "auto" {
        return Ok(None);
    }
    match text.parse::<f64>() {
        Ok(g) if g.is_finite() && g > 0.0 => Ok(Some((g * f64::from(1u32 << 30)) as u64)),
        _ => Err(format!("{MEMORY_SETTING_VARIABLE}={text}: not a positive number of GiB or auto")),
    }
}

/// The memory limit of a cgroup v2 path: the tightest `memory.max` or `memory.high` on the way
/// from `root`/`path` up to `root` (`max` = unlimited), with the use (`memory.current`) of the
/// cgroup that holds that limit. `None` when no cgroup on the path limits memory.
#[cfg(target_os = "linux")]
pub fn cgroup_limit_in(root: &std::path::Path, path: &str) -> Option<(u64, u64)> {
    let read = |dir: &std::path::Path, file: &str| -> Option<u64> {
        std::fs::read_to_string(dir.join(file)).ok()?.trim().parse().ok()
    };
    let mut best: Option<(u64, u64)> = None;
    let mut dir = root.join(path.trim_start_matches('/'));
    loop {
        for file in ["memory.max", "memory.high"] {
            if let Some(limit) = read(&dir, file)
                && best.is_none_or(|(b, _)| limit < b)
            {
                // The file cache is reclaimable: it is not use (as `MemAvailable` counts it).
                let cache = std::fs::read_to_string(dir.join("memory.stat"))
                    .ok()
                    .and_then(|t| t.lines().find_map(|l| l.strip_prefix("file ")?.trim().parse().ok()))
                    .unwrap_or(0u64);
                let used = read(&dir, "memory.current").unwrap_or(0).saturating_sub(cache);
                best = Some((limit, used));
            }
        }
        if dir == root || !dir.pop() || !dir.starts_with(root) {
            return best;
        }
    }
}

/// The memory limit of this process's own cgroup and its parents (limit, use), where it has one.
#[cfg(target_os = "linux")]
pub fn cgroup_limit() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = text.lines().find_map(|l| l.strip_prefix("0::"))?;
    cgroup_limit_in(std::path::Path::new("/sys/fs/cgroup"), path)
}

/// `MemTotal` of `/proc/meminfo`.
#[cfg(target_os = "linux")]
fn machine_memory_total() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// The memory this process may use, where the system reports it (Linux: `MemTotal` of
/// `/proc/meminfo`, or the memory limit of the process's cgroup and its parents when that is
/// smaller: a container, a systemd slice, a CI runner; pxc-ckgm).
#[cfg(target_os = "linux")]
pub fn physical_memory() -> Option<u64> {
    let total = machine_memory_total()?;
    Some(cgroup_limit().map_or(total, |(limit, _)| limit.min(total)))
}

/// Where [`physical_memory`] comes from: `cgroup` when a cgroup limit is the smaller, else
/// `machine`.
#[cfg(target_os = "linux")]
pub fn physical_memory_source() -> &'static str {
    match (machine_memory_total(), cgroup_limit()) {
        (Some(total), Some((limit, _))) if limit < total => "cgroup",
        _ => "machine",
    }
}

/// Where [`physical_memory`] comes from (macOS, Windows, FreeBSD: the machine).
#[cfg(not(target_os = "linux"))]
pub fn physical_memory_source() -> &'static str {
    "machine"
}

/// The physical memory, where the system reports it (macOS, Windows, FreeBSD: through `sysinfo`).
#[cfg(not(target_os = "linux"))]
pub fn physical_memory() -> Option<u64> {
    use sysinfo::{MemoryRefreshKind, RefreshKind, System};
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return None;
    }
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    Some(system.total_memory()).filter(|&total| total > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cgroup limit on the path (here the parent's, the child is `max`) lowers the memory, and
    /// the tightest of `memory.max` and `memory.high` counts (pxc-ckgm).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_cgroup_limit_is_the_tightest_on_the_path() {
        let root = std::env::temp_dir().join(format!("pxc-cgroup-test-{}", std::process::id()));
        let leaf = root.join("a/b");
        std::fs::create_dir_all(&leaf).unwrap();
        let put =
            |dir: &std::path::Path, file: &str, text: &str| std::fs::write(dir.join(file), text).unwrap();
        put(&root, "memory.max", "max\n");
        put(&root.join("a"), "memory.max", "103079215104\n");
        put(&root.join("a"), "memory.current", "5000\n");
        put(&root.join("a"), "memory.stat", "anon 1\nfile 4000\n");
        put(&root.join("a"), "memory.high", "max\n");
        put(&leaf, "memory.max", "max\n");
        put(&leaf, "memory.high", "206158430208\n");
        assert_eq!(cgroup_limit_in(&root, "/a/b"), Some((96 << 30, 1000)));
        assert_eq!(cgroup_limit_in(&root, "/"), None, "unlimited at the root");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The budget is a share of the machine's memory, never a constant (pxc-h2x3: a fixed
    /// 256 MiB stopped C3 on 415 photos, on a machine with 184 GB).
    #[test]
    fn the_read_budget_follows_the_memory_of_the_machine() {
        assert_eq!(budget_of(Some(8 << 30), None).bytes, 6 << 30);
        assert_eq!(budget_of(Some(184 << 30), None).bytes, 138 << 30);
        assert_eq!(budget_of(None, None).bytes, 12 << 30, "the smallest workstation is assumed");
        assert_eq!(budget_of(Some(184 << 30), Some(12 << 30)).bytes, 12 << 30, "the node setting lowers it");
        assert_eq!(budget_of(Some(8 << 30), Some(12 << 30)).bytes, 6 << 30, "never raises it");
    }
}
