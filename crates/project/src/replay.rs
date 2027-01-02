//! Replay: reads the recovery set (every accepted sequenced record) in the project-wide order
//! (plans/fv/jobs.md §4.6 "Publish a durable prefix, in order", "A restart is a new epoch").
//!
//! For each epoch the records must be adjacent from sequence number 1:
//! - An epoch that a later lease closes is accepted up to the line of that lease; records after
//!   the line (delayed writes of an old host) are ignored. A missing or damaged record at or
//!   below the line is a storage error.
//! - The newest epoch is accepted up to its incomplete tail (numbers with no record). A
//!   missing record with a later record after it, a damaged record, or a durable mark above
//!   the end is a storage error, never a tail: publication with no replacement never leaves a
//!   short file under a final name.
//!
//! The working state (`run/`: requests, job folders, clean-up, marks) can be deleted when no
//! job runs or is paused. Its records leave gaps in the order of the epochs they belonged to,
//! which are not damage there: while `run/` is missing every epoch is read with gaps (and its
//! present records as confirmed), and the lease of the next writer records the reset
//! ([`Lease::run_reset`]), so the epochs before it are read with gaps from then on. The order of
//! the records that remain, and the lines of the leases, are checked as before.

use std::collections::BTreeMap;
#[cfg(feature = "native")]
use std::io::{self, Read};
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "native")]
use cap_std::fs::Dir;
#[cfg(feature = "native")]
use parallaxcraft_store::READ_BUDGET;
#[cfg(feature = "native")]
use rayon::prelude::*;
use serde::Deserialize;

use crate::layout::Stream;
#[cfg(feature = "native")]
use crate::layout::{JOBS, LEASES, MARKS, RUN, parse_record_file_name, record_file_name};
#[cfg(feature = "native")]
use crate::{ProjectError, record};

/// A lease: the start of an epoch.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lease {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub epoch: u64,
    /// The node that took the epoch.
    pub node: String,
    /// The end of the accepted prefix of the epoch before, when it had records: (epoch, last
    /// accepted sequence number).
    pub line: Option<Line>,
    /// The writer of this epoch found `run/` deleted: the records of the epochs before it that
    /// lived there are gone, so their gaps are not damage.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub run_reset: bool,
}

/// The end of the accepted prefix of an earlier epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub epoch: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub seq: u64,
}

/// One accepted record.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub epoch: u64,
    pub seq: u64,
    pub stream: Stream,
    pub item: toml::Table,
    /// Covered by a durable mark, or by the line of a later lease. A read-only process shows
    /// only confirmed records as confirmed.
    pub confirmed: bool,
}

/// What replay found for one epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochState {
    pub lease: Lease,
    /// The last accepted sequence number (0: none).
    pub accepted_through: u64,
    /// The highest durable mark (0: none).
    pub marked_through: u64,
    /// The last record that is confirmed: covered by a mark or by the line of a later lease, or
    /// of an epoch that is read with gaps.
    pub confirmed_through: u64,
    /// A later lease closes the epoch.
    pub closed: bool,
}

/// The recovery set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Replay {
    /// Accepted records in the project-wide order.
    pub entries: Vec<Entry>,
    pub epochs: BTreeMap<u64, EpochState>,
}

impl Replay {
    /// The newest epoch.
    pub fn last_epoch(&self) -> u64 {
        self.epochs.keys().next_back().copied().unwrap_or(0)
    }

    /// The end of the accepted prefix: the last accepted record, if any.
    pub fn end(&self) -> Option<(u64, u64)> {
        self.entries.last().map(|e| (e.epoch, e.seq))
    }
}

/// The listing of the recovery set: the accepted record files of each stream by their names, with
/// the order, the gaps, the lines and the marks checked, and no body read. What rebuilds its
/// state from the records reads them from here a stream at a time ([`crate::Project::read_log`]),
/// so the records of a project are never in memory together (pxc-79nw: as tables they take five
/// times their files, and the coordinator of a project with 23 interrupted jobs held 1.1 GiB).
#[cfg(feature = "native")]
#[derive(Clone, Debug, Default)]
pub struct Log {
    pub epochs: BTreeMap<u64, EpochState>,
    /// The record files of each stream that has one, in the project-wide order.
    streams: BTreeMap<Stream, Vec<LogFile>>,
}

/// One record file of a [`Log`].
#[cfg(feature = "native")]
#[derive(Clone, Copy, Debug)]
struct LogFile {
    epoch: u64,
    first: u64,
    count: u64,
    stream: Stream,
}

#[cfg(feature = "native")]
impl LogFile {
    fn path(&self) -> String {
        format!("{}/{}", self.stream.folder(), record_file_name(self.epoch, self.first, self.count))
    }

    /// The items of the file, checked against its name.
    fn read<T: serde::de::DeserializeOwned>(&self, folder: &Dir) -> Result<Vec<T>, ProjectError> {
        let path = self.path();
        let body = read_body(folder, &path)?;
        let batch: Batch<T> = toml::from_str(&body).map_err(|e| {
            // Records of another format are not damage: only text that is no record file is.
            match toml::from_str::<Batch<toml::Table>>(&body) {
                Ok(_) => ProjectError::Record(format!("{path}: {e}")),
                Err(e) => storage_error(format!("{path}: {e}")),
            }
        })?;
        let named = (self.epoch.to_string(), self.first.to_string(), self.count.to_string());
        if (&batch.epoch, &batch.first, &batch.count) != (&named.0, &named.1, &named.2)
            || batch.items.len() as u64 != self.count
        {
            return Err(storage_error(format!("{path} does not agree with its name")));
        }
        Ok(batch.items)
    }
}

#[cfg(feature = "native")]
impl Log {
    /// The newest epoch.
    pub fn last_epoch(&self) -> u64 {
        self.epochs.keys().next_back().copied().unwrap_or(0)
    }

    /// The end of the accepted prefix: the last accepted record, if any.
    pub fn end(&self) -> Option<(u64, u64)> {
        self.streams.values().filter_map(|files| files.last()).map(|f| (f.epoch, f.first + f.count - 1)).max()
    }

    /// The streams that have records.
    pub fn streams(&self) -> impl Iterator<Item = Stream> + '_ {
        self.streams.keys().copied()
    }

    /// The files of `streams` in the project-wide order.
    fn files_of(&self, streams: &[Stream]) -> Vec<LogFile> {
        let mut files: Vec<LogFile> =
            streams.iter().filter_map(|s| self.streams.get(s)).flatten().copied().collect();
        files.sort_by_key(|f| (f.epoch, f.first));
        files
    }

    /// The records of `streams` from `folder`, in the project-wide order, each given to `visit`
    /// with its stream. The files are read and typed side by side, [`READ_TOGETHER`] at a time.
    pub(crate) fn read<T, E>(
        &self,
        folder: &Dir,
        streams: &[Stream],
        visit: &mut dyn FnMut(Stream, T) -> Result<(), E>,
    ) -> Result<(), E>
    where
        T: serde::de::DeserializeOwned + Send,
        E: From<ProjectError>,
    {
        for files in self.files_of(streams).chunks(READ_TOGETHER) {
            let read = typed(folder, files);
            for (file, items) in files.iter().zip(read) {
                for item in items? {
                    visit(file.stream, item)?;
                }
            }
        }
        Ok(())
    }

    /// The records of `streams` from `folder` as the recovery set holds them.
    pub(crate) fn replay(&self, folder: &Dir, streams: &[Stream]) -> Result<Replay, ProjectError> {
        let files = self.files_of(streams);
        let read = typed::<toml::Table>(folder, &files);
        let mut out = Replay { entries: Vec::new(), epochs: self.epochs.clone() };
        for (file, items) in files.iter().zip(read) {
            let through = self.epochs.get(&file.epoch).map_or(0, |e| e.confirmed_through);
            for (seq, item) in (file.first..).zip(items?) {
                out.entries.push(Entry {
                    epoch: file.epoch,
                    seq,
                    stream: file.stream,
                    item,
                    confirmed: seq <= through,
                });
            }
        }
        Ok(out)
    }

    /// Checks every body against its header (length and hash), side by side; no body is kept.
    fn check_bodies(&self, folder: &Dir) -> Result<(), ProjectError> {
        let all: Vec<Stream> = self.streams().collect();
        let files = self.files_of(&all);
        let checked: Vec<Result<(), ProjectError>> =
            on_record_threads(|| files.par_iter().map(|f| read_body(folder, &f.path()).map(drop)).collect());
        checked.into_iter().collect()
    }
}

/// The items of `files`, read and typed side by side on the record threads, in the order of
/// `files`. Each thread starts with the file of its rank by size, the first thread with the
/// largest: the memory a thread frees stays in its own heap, so a large file (the plan of a
/// stage) that went to any free thread left every heap as large after a few jobs (pxc-79nw: 12
/// interrupted jobs of gopro-415 kept 760 MiB for 88 MiB of state).
#[cfg(feature = "native")]
fn typed<T: serde::de::DeserializeOwned + Send>(
    folder: &Dir,
    files: &[LogFile],
) -> Vec<Result<Vec<T>, ProjectError>> {
    // A file that cannot be asked for its size is read last, and the read says why.
    let size = |f: &LogFile| folder.metadata(f.path()).map_or(0, |m| m.len());
    let mut by_size: Vec<(u64, usize)> = files.iter().enumerate().map(|(i, f)| (size(f), i)).collect();
    by_size.sort_by_key(|&(bytes, i)| (std::cmp::Reverse(bytes), i));
    let mut read: Vec<(usize, Result<Vec<T>, ProjectError>)> = on_record_threads(|| {
        let next = AtomicUsize::new(rayon::current_num_threads());
        let of_thread = rayon::broadcast(|thread| {
            let mut rank = thread.index();
            let mut out = Vec::new();
            while let Some(&(_, i)) = by_size.get(rank) {
                out.push((i, files[i].read(folder)));
                rank = next.fetch_add(1, Ordering::Relaxed);
            }
            out
        });
        of_thread.into_iter().flatten().collect()
    });
    read.sort_by_key(|(i, _)| *i);
    read.into_iter().map(|(_, items)| items).collect()
}

/// The record files that [`Log::read`] holds typed at a time.
#[cfg(feature = "native")]
const READ_TOGETHER: usize = 64;

/// Runs `pass` again while its finding of damage changes ([`replay`] says why).
#[cfg(feature = "native")]
fn settled<R>(mut pass: impl FnMut() -> Result<R, ProjectError>) -> Result<R, ProjectError> {
    let mut last: Option<String> = None;
    for _ in 1..PASSES {
        match pass() {
            Err(ProjectError::Damaged(what)) if last.as_deref() != Some(what.as_str()) => last = Some(what),
            done => return done,
        }
    }
    pass()
}

/// The listing of the recovery set. `check`: every body is checked too (a writer that opens:
/// nothing is written after damage), `run_gone`: as for [`replay_run_gone`].
#[cfg(feature = "native")]
pub(crate) fn log(folder: &Dir, run_gone: bool, check: bool) -> Result<Log, ProjectError> {
    settled(|| {
        let (log, finding) = list(folder, run_gone, !check, &mut |_| {})?;
        if check {
            // A damaged body before the finding of the names is reported first.
            log.check_bodies(folder)?;
        }
        finding.map_or(Ok(log), Err)
    })
}

#[cfg(feature = "native")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch<T> {
    epoch: String,
    first: String,
    count: String,
    items: Vec<T>,
}

#[cfg(feature = "native")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mark {
    #[serde(with = "parallaxcraft_types::u64_text")]
    epoch: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    through: u64,
}

#[cfg(feature = "native")]
fn storage_error(what: String) -> ProjectError {
    ProjectError::Damaged(what)
}

#[cfg(feature = "native")]
fn file_names(folder: &Dir, path: &str) -> Result<Vec<String>, ProjectError> {
    let dir = match folder.open_dir(path) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(ProjectError::storage("open a record folder")(e)),
    };
    let mut names = Vec::new();
    for entry in dir.entries().map_err(ProjectError::storage("list a record folder"))? {
        let entry = entry.map_err(ProjectError::storage("list a record folder"))?;
        if let Ok(name) = entry.file_name().into_string() {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

#[cfg(feature = "native")]
fn read_body(folder: &Dir, path: &str) -> Result<String, ProjectError> {
    read_body_within(folder, path, READ_BUDGET.bytes)
}

/// The checked body of a record file of at most `budget` bytes. The header line is read first: a
/// file whose length is not the one it states is damage, and is not read further. A whole file
/// above the budget is no damage: a machine with more memory reads it.
#[cfg(feature = "native")]
fn read_body_within(folder: &Dir, path: &str, budget: u64) -> Result<String, ProjectError> {
    let read = || ProjectError::storage("read a record");
    let damaged = |e: record::RecordFormatError| storage_error(format!("{path}: {e}"));
    let mut file = folder.open(path).map_err(read())?;
    let length = file.metadata().map_err(read())?.len();
    let mut bytes = Vec::new();
    file.by_ref().take(record::HEADER_BYTES as u64).read_to_end(&mut bytes).map_err(read())?;
    record::header(&bytes).and_then(|h| h.check_file(length)).map_err(damaged)?;
    if length > budget {
        return Err(ProjectError::TooLarge { path: path.into(), needed: length, budget });
    }
    file.read_to_end(&mut bytes).map_err(read())?;
    record::decode(&bytes).map(str::to_string).map_err(damaged)
}

/// Reads the leases.
#[cfg(feature = "native")]
pub(crate) fn leases(folder: &Dir) -> Result<BTreeMap<u64, Lease>, ProjectError> {
    let mut out = BTreeMap::new();
    for name in file_names(folder, LEASES)? {
        let Some(epoch) = name.strip_suffix(".toml").and_then(parallaxcraft_types::u64_text::parse) else {
            continue;
        };
        let path = format!("{LEASES}/{name}");
        let lease: Lease =
            toml::from_str(&read_body(folder, &path)?).map_err(|e| storage_error(format!("{path}: {e}")))?;
        if lease.epoch != epoch {
            return Err(storage_error(format!("{path} names epoch {}", lease.epoch)));
        }
        out.insert(epoch, lease);
    }
    Ok(out)
}

/// Passes of [`replay`] before a finding that keeps changing is reported as it stands.
#[cfg(feature = "native")]
const PASSES: usize = 16;

/// Reads the whole recovery set.
///
/// The folders are listed one after another, not at one instant, so while the writer works a
/// pass can see a record whose earlier record went into a folder listed before it was
/// published: a gap that is not one. The writer publishes in order and never removes a record,
/// so a record that was there when a pass saw a later one is in every listing after that pass.
/// A finding is damage only when the next pass, listed after this one, finds it again;
/// a different finding means the writer went on, and the pass is repeated.
#[cfg(feature = "native")]
pub(crate) fn replay(folder: &Dir) -> Result<Replay, ProjectError> {
    replay_run_gone(folder, !folder.is_dir(RUN))
}

/// [`replay`], told whether `run/` was missing (a writer that opens finds it gone before it
/// makes it again).
#[cfg(feature = "native")]
pub(crate) fn replay_run_gone(folder: &Dir, run_gone: bool) -> Result<Replay, ProjectError> {
    replay_with(folder, run_gone, &mut |_| {})
}

/// The records of the streams that `wanted` takes, alone, for a reader (pxc-pxo4). The accepted
/// prefix of each epoch and what is confirmed come from the listing of names, as in
/// [`replay`] (plans/fv/jobs.md §4.6: recovery finds the tail from a listing of names): the
/// order checks are the same, so the records given are the ones the whole replay gives. Only
/// the bodies of the wanted streams are read, and of the durable marks the highest of each
/// epoch; damage in a body it does not read is the whole replay's to find (a writer's open).
#[cfg(feature = "native")]
pub(crate) fn replay_streams(folder: &Dir, streams: &[Stream]) -> Result<Replay, ProjectError> {
    settled(|| {
        let (log, finding) = list(folder, !folder.is_dir(RUN), true, &mut |_| {})?;
        let replay = log.replay(folder, streams)?;
        finding.map_or(Ok(replay), Err)
    })
}

/// [`replay`], calling `listed` after each record folder is listed (a test publishes there).
#[cfg(feature = "native")]
fn replay_with(
    folder: &Dir,
    run_gone: bool,
    listed: &mut dyn FnMut(&Stream),
) -> Result<Replay, ProjectError> {
    settled(|| {
        let (log, finding) = list(folder, run_gone, false, listed)?;
        let all: Vec<Stream> = log.streams().collect();
        let replay = log.replay(folder, &all)?;
        finding.map_or(Ok(replay), Err)
    })
}

/// Runs `work` on the threads that read and type the records of a replay side by side
/// (pxc-44s2): at most [`RECORD_THREADS`], since each thread's allocations stay in a heap of its
/// own: on fullframe-2047 (1.1 GB of records) a writer's open on the machine's 32 threads took
/// 79 s and kept 26 GB, on eight 103 s and 23 GB, where reading on one thread took 345 s and 17 GB.
/// Without its pool (the system gave no threads), `work` runs on the caller's.
#[cfg(feature = "native")]
pub fn on_record_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(RECORD_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("records-{i}"))
            .build()
            .ok()
    });
    match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

/// The most threads of [`on_record_threads`].
#[cfg(feature = "native")]
const RECORD_THREADS: usize = 8;

/// Lists the record folders once: the accepted files, and the first finding of their names. The
/// names decide the order, the accepted prefix of each epoch and what is confirmed; the files
/// before the finding are in the listing, so a reader reports a damaged body before it first, as
/// a read in order does. `highest_marks`: only the highest mark of each epoch is read (a lower
/// one confirms less).
#[cfg(feature = "native")]
fn list(
    folder: &Dir,
    run_gone: bool,
    highest_marks: bool,
    listed: &mut dyn FnMut(&Stream),
) -> Result<(Log, Option<ProjectError>), ProjectError> {
    let leases = leases(folder)?;
    let mut marks: BTreeMap<u64, u64> = BTreeMap::new();
    let mut mark_names: Vec<(u64, u64, String)> = file_names(folder, MARKS)?
        .into_iter()
        .filter_map(|name| match parse_record_file_name(&name) {
            Some((epoch, through, 1)) => Some((epoch, through, name)),
            _ => None,
        })
        .collect();
    if highest_marks {
        mark_names.sort_by_key(|(epoch, through, _)| (*epoch, std::cmp::Reverse(*through)));
        mark_names.dedup_by_key(|(epoch, _, _)| *epoch);
    }
    for (epoch, through, name) in mark_names {
        let path = format!("{MARKS}/{name}");
        let mark: Mark =
            toml::from_str(&read_body(folder, &path)?).map_err(|e| storage_error(format!("{path}: {e}")))?;
        if (mark.epoch, mark.through) != (epoch, through) {
            return Err(storage_error(format!("{path} does not agree with its name")));
        }
        let m = marks.entry(epoch).or_insert(0);
        *m = (*m).max(through);
    }

    // Every stream: the fixed ones and those of each job folder.
    let mut streams: Vec<Stream> = Stream::fixed().to_vec();
    for name in file_names(folder, JOBS)? {
        if let Some(job) = parallaxcraft_types::u64_text::parse(&name) {
            streams.extend(Stream::of_job(job));
        }
    }
    let mut files: BTreeMap<u64, Vec<LogFile>> = BTreeMap::new();
    for stream in &streams {
        for name in file_names(folder, &stream.folder())? {
            if let Some((epoch, first, count)) = parse_record_file_name(&name) {
                files.entry(epoch).or_default().push(LogFile { epoch, first, count, stream: *stream });
            }
        }
        listed(stream);
    }

    // Epochs below this one are read with gaps: their working state is gone.
    let gaps_below = if run_gone {
        u64::MAX
    } else {
        leases.iter().rev().find(|(_, l)| l.run_reset).map_or(0, |(e, _)| *e)
    };

    let mut out = Log::default();
    let mut finding: Option<ProjectError> = None;
    'epochs: for (&epoch, lease) in &leases {
        let gaps = epoch < gaps_below;
        // The lease of the next epoch closes this one with its line.
        let closing = leases.range(epoch + 1..).next().map(|(_, l)| l);
        let line_end = closing.map(|l| match l.line {
            Some(line) if line.epoch == epoch => line.seq,
            _ => 0,
        });
        let mut ranges = files.remove(&epoch).unwrap_or_default();
        ranges.sort_by_key(|f| f.first);
        let mut expected = 1u64;
        for file in ranges {
            let LogFile { first, count, stream, .. } = file;
            if let Some(end) = line_end
                && first > end
            {
                // A delayed write of a closed epoch: ignored.
                break;
            }
            if first < expected || (first > expected && !gaps) {
                finding = Some(storage_error(if first < expected {
                    format!("{} overlaps the record before it", file.path())
                } else {
                    format!("record {epoch}-{expected} is missing before {}", file.path())
                }));
                break 'epochs;
            }
            let last = first + count - 1;
            if let Some(end) = line_end
                && last > end
            {
                finding =
                    Some(storage_error(format!("{} crosses the accepted line {epoch}-{end}", file.path())));
                break 'epochs;
            }
            expected = last + 1;
            out.streams.entry(stream).or_default().push(file);
        }
        let marked_through = marks.get(&epoch).copied().unwrap_or(0);
        let accepted_through = match line_end {
            Some(end) if gaps => end,
            _ => expected - 1,
        };
        if let Some(end) = line_end
            && accepted_through < end
        {
            finding =
                Some(storage_error(format!("records of epoch {epoch} up to its line {end} are missing")));
            break;
        }
        if marked_through > accepted_through && !gaps {
            finding = Some(storage_error(format!(
                "the durable mark {epoch}-{marked_through} covers records that are missing"
            )));
            break;
        }
        let confirmed_through = if line_end.is_some() || gaps { accepted_through } else { marked_through };
        out.epochs.insert(
            epoch,
            EpochState {
                lease: lease.clone(),
                accepted_through,
                marked_through,
                confirmed_through,
                closed: line_end.is_some(),
            },
        );
    }
    if finding.is_none()
        && let Some((epoch, _)) = files.iter().find(|(_, v)| !v.is_empty())
    {
        finding = Some(storage_error(format!("records of epoch {epoch} have no lease")));
    }
    Ok((out, finding))
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;

    fn record_bytes(epoch: u64, first: u64) -> Vec<u8> {
        let text =
            format!("epoch = \"{epoch}\"\nfirst = \"{first}\"\ncount = \"1\"\n[[items]]\nn = {first}\n");
        record::encode(&text)
    }

    /// pxc-kw3w: the plan record of a large photo set passed a fixed limit. A record is refused
    /// only above the memory budget, and that is named as such, never as damage; a header that
    /// states more bytes than the file has is damage, found before the body is read.
    #[test]
    fn a_record_is_limited_by_the_budget_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let body = format!("n = \"{}\"\n", "7".repeat(5000));
        let bytes = record::encode(&body);
        let length = bytes.len() as u64;
        folder.write("whole.toml", &bytes).unwrap();
        assert_eq!(read_body_within(&folder, "whole.toml", length).unwrap(), body);
        assert!(matches!(
            read_body_within(&folder, "whole.toml", length - 1),
            Err(ProjectError::TooLarge { needed, budget, .. }) if (needed, budget) == (length, length - 1)
        ));
        let stated = format!("pxc-record 1 {} ", body.len());
        let text = String::from_utf8(bytes).unwrap();
        for wrong in [body.len() as u64 + 1, u64::MAX] {
            folder.write("cut.toml", text.replacen(&stated, &format!("pxc-record 1 {wrong} "), 1)).unwrap();
            assert!(matches!(read_body_within(&folder, "cut.toml", 1), Err(ProjectError::Damaged(_))));
        }
    }

    /// pxc-9uf: the writer publishes record 3 into `requests` after the reader listed that
    /// folder, and record 4 into `cache` before the reader lists it. The first pass sees a gap
    /// that is not one; the next pass sees both, and the read succeeds.
    #[test]
    fn a_record_published_behind_the_listing_is_not_a_gap() {
        let tmp = tempfile::tempdir().unwrap();
        let mut request = toml::Table::new();
        request.insert("request_id".into(), "make".into());
        drop(crate::Project::create(tmp.path(), "P", "local", &request).unwrap());
        let folder = Dir::open_ambient_dir(tmp.path().join("P.files"), cap_std::ambient_authority()).unwrap();
        let (mut published, mut passes) = (false, 0);
        let replay = replay_with(&folder, false, &mut |stream| {
            if *stream == Stream::Requests {
                passes += 1;
            }
            if *stream == Stream::Requests && !published {
                published = true;
                for (first, to) in [(3, Stream::Requests), (4, Stream::Cache)] {
                    let path = format!("{}/{}", to.folder(), record_file_name(1, first, 1));
                    folder.write(path, record_bytes(1, first)).unwrap();
                }
            }
        })
        .unwrap();
        assert_eq!(passes, 2);
        assert_eq!(replay.entries.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2, 3, 4]);
    }
}
