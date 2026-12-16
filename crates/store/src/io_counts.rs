//! What the file work of this process cost so far (plans/fv/platform.md §3.10 rule 7: the record
//! of a run says where its time went): files and folders created, the time in reads and writes
//! of artifacts, scratch entries and source files, and the flushes and publications of
//! `craft-atomic-publish`. The times are summed over the threads that waited for them, so a
//! task's I/O time can pass its wall time. A runner runs one task at a time: the difference of
//! two readings around a task is the task's. A report: no decision reads it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub use craft_atomic_publish::counts::{Counted, Counts as NativeCounts};

/// The file work of this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoCounts {
    /// Files created (temporary files of new artifacts, scratch entries), with the time of
    /// their creation.
    pub created: Counted,
    /// Folder paths made sure of before a file is created or published (each folder of the path
    /// made, or found to exist), with their time.
    pub folders: Counted,
    /// Reads (an open and its reads), with their time.
    pub reads: Counted,
    /// Writes of bytes to files, with their time (not their flush).
    pub writes: Counted,
    /// Opens of artifact files and of location index entries for reads (a failed open too),
    /// with their time: part of the reads and their time.
    pub opens: Counted,
    /// The flushes and publications.
    pub native: NativeCounts,
}

impl IoCounts {
    /// What happened after `before`, a reading of this process.
    pub fn since(&self, before: &IoCounts) -> IoCounts {
        let d =
            |a: Counted, b: Counted| Counted { n: a.n.saturating_sub(b.n), us: a.us.saturating_sub(b.us) };
        IoCounts {
            created: d(self.created, before.created),
            folders: d(self.folders, before.folders),
            reads: d(self.reads, before.reads),
            writes: d(self.writes, before.writes),
            opens: d(self.opens, before.opens),
            native: self.native.since(&before.native),
        }
    }

    /// Flushes of files and folders together.
    pub fn syncs(&self) -> Counted {
        let (f, d) = (self.native.syncs, self.native.dir_syncs);
        Counted { n: f.n.saturating_add(d.n), us: f.us.saturating_add(d.us) }
    }

    /// All the time in file work: creations, folders, reads, writes, flushes and publications.
    pub fn total_us(&self) -> u64 {
        [
            self.created,
            self.folders,
            self.reads,
            self.writes,
            self.native.syncs,
            self.native.dir_syncs,
            self.native.publishes,
        ]
        .iter()
        .fold(0u64, |sum, c| sum.saturating_add(c.us))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Op {
    Create,
    Folders,
    Read,
    Write,
    Open,
}

static COUNTS: [(AtomicU64, AtomicU64); 5] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 5];

/// Runs `f`, an operation of kind `op`, and counts it with its time.
pub(crate) fn timed<T>(op: Op, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    let (n, us) = &COUNTS[op as usize];
    n.fetch_add(1, Ordering::Relaxed);
    us.fetch_add(u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX), Ordering::Relaxed);
    out
}

/// The counts of this process so far.
pub fn now() -> IoCounts {
    let of = |op: Op| {
        let (n, us) = &COUNTS[op as usize];
        Counted { n: n.load(Ordering::Relaxed), us: us.load(Ordering::Relaxed) }
    };
    IoCounts {
        created: of(Op::Create),
        folders: of(Op::Folders),
        reads: of(Op::Read),
        writes: of(Op::Write),
        opens: of(Op::Open),
        native: craft_atomic_publish::counts::now(),
    }
}
