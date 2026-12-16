//! Who holds the GPU when (plans/speed.md §S3 "Who holds the GPU when"): admission lets a few
//! GPU tasks be in flight (by their GPU places, `Resources::GPU_PLACES` for a GPU), and the
//! device itself goes to one task at a time, only for its device part. A task takes the device
//! with [`DeviceHold::take`] (through `TaskEnv::gpu`) after its decode and reads and gives it
//! back when it drops the hold, before its encode and publication. So the CPU work of the other
//! GPU tasks in flight runs beside one task's kernels, and the device still runs one task's
//! passes at a time, as with one GPU slot.
//!
//! The device has two places (plans/fv/jobs.md §4.7 "GPU slots", the decision rule; row M4-10).
//! A hold takes both, so the device runs one task's passes at a time; a depth task whose kind
//! shares the device, with the internal control of two depth tasks per GPU
//! (`parallaxcraft_pipeline::controls`), takes one, so two such tasks hold it at once and never
//! beside any other task.
//!
//! The hold has two parts: the places of this process (task threads of one process, the tests)
//! and an operating-system lock of a file per place next to the workstation record (runner
//! processes, and the project processes of the workstation): `gpu.lock` and `gpu.lock.2`, or with
//! a named device ([`lock_file_of`]) `gpu-<device>.lock` and its `.2`. A hold of both locks them
//! in that order. A runner with no record has the places of its process only.
//!
//! Each physical GPU has its own lease (plans/fv/jobs.md §4.7 "GPU slots": a node with two GPUs
//! runs two tasks' device parts at once): the places of this process are counted per lock file,
//! and each device has its own files.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use parallaxcraft_pipeline::task::TaskFailure;

/// The name of the lock file of the device's first place, in the folder of the workstation
/// record; the second place's is this name with `.2`.
pub const LOCK_FILE: &str = "gpu.lock";

/// The name of the lock file of the device whose `gpu` setting text (its id) is `device`: one
/// per physical device, in the folder of the workstation record.
pub fn lock_file_of(device: &str) -> String {
    let name: String =
        device.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    format!("gpu-{name}.lock")
}

/// The places of the device.
const PLACES: u32 = 2;

/// How long a waiting task sleeps between two looks at the lock file or its cancel flag.
const POLL: Duration = Duration::from_millis(1);

/// The places of each device that tasks of this process hold (by the device's lock file; ""
/// with none), and the signal of a release.
static HELD: Mutex<BTreeMap<PathBuf, u32>> = Mutex::new(BTreeMap::new());
static RELEASED: Condvar = Condvar::new();

/// The device, held by one task (or, shared, by two depth tasks): released when dropped.
#[derive(Debug)]
pub struct DeviceHold {
    /// The device (its lock file; empty with none).
    device: PathBuf,
    /// The places this hold has of this process.
    places: u32,
    /// The locked files (closing one ends its lock); none with no lock file.
    files: Vec<File>,
}

/// The lock file of place `k` (0 or 1) beside `lock`.
fn place_file(lock: &Path, k: usize) -> PathBuf {
    if k == 0 {
        lock.to_path_buf()
    } else {
        let mut name = lock.as_os_str().to_owned();
        name.push(".2");
        PathBuf::from(name)
    }
}

impl DeviceHold {
    /// Waits until the device is free for this hold, then holds it: first the places of this
    /// process, then the locks of the files of `lock` (if one is given). `shared`: one place,
    /// beside at most one other shared hold; else both, alone. A cancel while it waits ends the
    /// wait with [`TaskFailure::Cancelled`]; a lock file that cannot be opened is a storage
    /// failure.
    pub fn take(lock: Option<&Path>, cancel: &AtomicBool, shared: bool) -> Result<Self, TaskFailure> {
        let places = if shared { 1 } else { PLACES };
        let device = lock.map(Path::to_path_buf).unwrap_or_default();
        {
            let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
            while held.get(&device).copied().unwrap_or(0) + places > PLACES {
                if cancel.load(Ordering::Relaxed) {
                    return Err(TaskFailure::Cancelled);
                }
                held = RELEASED.wait_timeout(held, POLL * 10).unwrap_or_else(PoisonError::into_inner).0;
            }
            *held.entry(device.clone()).or_default() += places;
        }
        // From here the places are ours: a hold that drops releases them.
        let mut hold = DeviceHold { device, places, files: Vec::new() };
        let Some(path) = lock else { return Ok(hold) };
        let storage =
            |p: &Path, e: std::io::Error| TaskFailure::Storage(format!("the GPU lock {}: {e}", p.display()));
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder).map_err(|e| storage(path, e))?;
        }
        let open = |p: &Path| {
            std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(p)
                .map_err(|e| storage(p, e))
        };
        if shared {
            // Either place: the first that is free.
            let mut files = vec![open(&place_file(path, 0))?, open(&place_file(path, 1))?];
            loop {
                let mut free = None;
                for (k, file) in files.iter().enumerate() {
                    if craft_atomic_publish::try_lock_exclusive(file)
                        .map_err(|e| storage(&place_file(path, k), e))?
                    {
                        free = Some(k);
                        break;
                    }
                }
                if let Some(k) = free {
                    hold.files.push(files.swap_remove(k));
                    return Ok(hold);
                }
                if cancel.load(Ordering::Relaxed) {
                    return Err(TaskFailure::Cancelled);
                }
                std::thread::sleep(POLL);
            }
        }
        // Both places, in their order, so two holds that want both never wait on each other.
        for k in 0..PLACES as usize {
            let p = place_file(path, k);
            let file = open(&p)?;
            while !craft_atomic_publish::try_lock_exclusive(&file).map_err(|e| storage(&p, e))? {
                if cancel.load(Ordering::Relaxed) {
                    return Err(TaskFailure::Cancelled);
                }
                std::thread::sleep(POLL);
            }
            hold.files.push(file);
        }
        Ok(hold)
    }
}

impl Drop for DeviceHold {
    fn drop(&mut self) {
        // Closing the files ends their locks; then the next task of this process may take the
        // places.
        self.files.clear();
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = held.get_mut(&self.device) {
            *n = n.saturating_sub(self.places);
            if *n == 0 {
                held.remove(&self.device);
            }
        }
        drop(held);
        RELEASED.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;
    use std::time::Instant;

    /// The device goes to one task at a time, across threads of one process and across holders
    /// of the lock file (a second open of the file stands for another process), and a cancel
    /// ends a wait. The contract of "Who holds the GPU when": without it two tasks' passes
    /// interleave on the device.
    #[test]
    fn the_device_goes_to_one_task_at_a_time() {
        let dir = std::env::temp_dir().join(format!("pxc-device-lock-{}", std::process::id()));
        let path = dir.join(LOCK_FILE);
        let inside = Arc::new(AtomicU32::new(0));
        let most = Arc::new(AtomicU32::new(0));
        let never = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..4 {
                let (inside, most, path) = (Arc::clone(&inside), Arc::clone(&most), path.clone());
                let never = &never;
                s.spawn(move || {
                    for _ in 0..5 {
                        let hold = DeviceHold::take(Some(&path), never, false).unwrap();
                        let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(2));
                        inside.fetch_sub(1, Ordering::SeqCst);
                        drop(hold);
                    }
                });
            }
        });
        assert_eq!(most.load(Ordering::SeqCst), 1, "two tasks held the device at once");

        // Another process holds the file lock: a task waits, and its cancel ends the wait.
        let other = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        assert!(craft_atomic_publish::try_lock_exclusive(&other).unwrap());
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let waiter = {
            let (cancel, path) = (Arc::clone(&cancel), path.clone());
            std::thread::spawn(move || DeviceHold::take(Some(&path), &cancel, false).map(|_| ()))
        };
        std::thread::sleep(Duration::from_millis(30));
        assert!(!waiter.is_finished(), "a task took the device that another process holds");
        cancel.store(true, Ordering::SeqCst);
        assert!(matches!(waiter.join().unwrap(), Err(TaskFailure::Cancelled)));
        assert!(started.elapsed() < Duration::from_secs(5));
        // The cancelled wait gave the flag back: the next task gets the device once the other
        // process lets go.
        drop(other);
        drop(DeviceHold::take(Some(&path), &never, false).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two GPUs (plans/fv/jobs.md §4.7 "GPU slots"; row M4-10): a whole hold of each device at
    /// once, in one process and through their lock files, while a second hold of either waits.
    /// Catches one lease for the node (the second GPU idle while the first runs a task's passes)
    /// and devices that share a place count.
    #[test]
    fn two_devices_are_held_at_once() {
        let dir = std::env::temp_dir().join(format!("pxc-device-two-{}", std::process::id()));
        let (a, b) = (dir.join(lock_file_of("pci:0000:01:00.0")), dir.join(lock_file_of("pci:0000:02:00.0")));
        assert_ne!(a, b);
        let never = AtomicBool::new(false);
        let hold_a = DeviceHold::take(Some(&a), &never, false).unwrap();
        let hold_b = DeviceHold::take(Some(&b), &never, false).unwrap();
        let cancel = AtomicBool::new(false);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| DeviceHold::take(Some(&a), &cancel, false).map(|_| ()));
            std::thread::sleep(Duration::from_millis(30));
            assert!(!waiter.is_finished(), "a second whole hold of a held device");
            cancel.store(true, Ordering::SeqCst);
            assert!(matches!(waiter.join().unwrap(), Err(TaskFailure::Cancelled)));
        });
        drop((hold_a, hold_b));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two depth tasks per GPU (plans/fv/jobs.md §4.7 "GPU slots"): shared holds go two at a
    /// time, across threads and lock-file holders, and never beside a hold of the whole device.
    /// Without it a second depth task runs beside a task that must have the device alone, or a
    /// third depth task joins the two.
    #[test]
    fn shared_holds_go_two_at_a_time_and_never_beside_a_whole_hold() {
        let dir = std::env::temp_dir().join(format!("pxc-device-share-{}", std::process::id()));
        let path = dir.join(LOCK_FILE);
        let shared = Arc::new(AtomicU32::new(0));
        let whole = Arc::new(AtomicU32::new(0));
        let (most_shared, beside) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicBool::new(false)));
        let never = AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..6 {
                let is_shared = t < 4;
                let (shared, whole, path) = (Arc::clone(&shared), Arc::clone(&whole), path.clone());
                let (most_shared, beside, never) = (Arc::clone(&most_shared), Arc::clone(&beside), &never);
                s.spawn(move || {
                    for _ in 0..5 {
                        let hold = DeviceHold::take(Some(&path), never, is_shared).unwrap();
                        let mine = if is_shared { &shared } else { &whole };
                        let now = mine.fetch_add(1, Ordering::SeqCst) + 1;
                        if is_shared {
                            most_shared.fetch_max(now, Ordering::SeqCst);
                        }
                        let other = if is_shared { &whole } else { &shared };
                        if other.load(Ordering::SeqCst) > 0 || (!is_shared && now > 1) {
                            beside.store(true, Ordering::SeqCst);
                        }
                        std::thread::sleep(Duration::from_millis(3));
                        mine.fetch_sub(1, Ordering::SeqCst);
                        drop(hold);
                    }
                });
            }
        });
        assert!(!beside.load(Ordering::SeqCst), "a whole hold ran beside another hold");
        assert_eq!(most_shared.load(Ordering::SeqCst), 2, "shared holds: at most two, and two do happen");

        // Another process holds one place: a shared hold takes the other, a whole hold waits.
        let other = std::fs::OpenOptions::new().write(true).open(place_file(&path, 0)).unwrap();
        assert!(craft_atomic_publish::try_lock_exclusive(&other).unwrap());
        drop(DeviceHold::take(Some(&path), &never, true).unwrap());
        let cancel = AtomicBool::new(false);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| DeviceHold::take(Some(&path), &cancel, false).map(|_| ()));
            std::thread::sleep(Duration::from_millis(30));
            assert!(
                !waiter.is_finished(),
                "a whole hold took a device of which another process holds a place"
            );
            cancel.store(true, Ordering::SeqCst);
            assert!(matches!(waiter.join().unwrap(), Err(TaskFailure::Cancelled)));
        });
        drop(other);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
